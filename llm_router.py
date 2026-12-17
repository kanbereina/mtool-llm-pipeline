#!/usr/bin/env python3
"""
多后端异步 LLM 路由核心（适配 DeepSeek 官方 + 自建中转站 + 兜底通道）
特性:
  - 按 provider 独立维护连接池、并发信号量与 QPS 限流器
  - 兼容 DeepSeek 自动前缀缓存统计 (prompt_cache_hit_tokens) 与 OpenAI/中转站 cached_tokens
  - 自动识别内容安全拦截 / 拒答话术，抛出 ContentFilterError 供上层二分隔离并切到 fallback 通道
  - 中转站容错：自动处理 HTTP 200 内嵌 error、自动降级不支持 response_format 的渠道、剥离 <think>
"""

import asyncio
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import orjson

    def fast_loads(data: bytes | str) -> Any:
        if isinstance(data, bytes) and data.startswith(b"\xef\xbb\xbf"):
            data = data[3:]
        elif isinstance(data, str) and data.startswith("\ufeff"):
            data = data[1:]
        return orjson.loads(data)

    def fast_dumps(obj: Any, indent: bool = False) -> str:
        opt = orjson.OPT_INDENT_2 if indent else 0
        return orjson.dumps(obj, option=opt).decode("utf-8")

except ImportError:
    import json

    def fast_loads(data: bytes | str) -> Any:
        if isinstance(data, bytes):
            data = data.decode("utf-8-sig")
        elif isinstance(data, str) and data.startswith("\ufeff"):
            data = data[1:]
        return json.loads(data)

    def fast_dumps(obj: Any, indent: bool = False) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2 if indent else None)


class ContentFilterError(RuntimeError):
    """命中模型内容审核或拒答话术，应立即隔离并降级到 fallback 通道，不盲目重试。"""


RE_CONTENT_FILTER_ERR = re.compile(
    r"(?i)(?:content\s*exists\s*risk|content_filter|content\s*policy|safety\s*system|"
    r"moderation|inappropriate\s*content|sensitive\s*content|sexually\s*explicit|"
    r"违禁|敏感内容|内容安全|审核未通过|拒绝回答)"
)

RE_REFUSAL_TEXT = re.compile(
    r"(?i)^(?:\s*(?:抱歉|对不起|很抱歉|十分抱歉)[，,。！!]?\s*(?:我无法|不能|无法为您|无法协助|无法翻译|无法处理|作为人工智能|作为AI)|"
    r"\s*(?:I(?:'m| am)?\s+sorry|Sorry|I\s+cannot|I\s+can't|As\s+an\s+AI)\b[^.\n]{0,80}(?:translate|assist|fulfill|comply|policy|inappropriate|explicit|content))"
)

RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.S)


def strip_thinking(text: str) -> str:
    return RE_THINK_BLOCK.sub("", text or "").strip()


def is_refusal_response(text: str) -> bool:
    cleaned = strip_thinking(text)
    if not cleaned:
        return True
    if len(cleaned) <= 220 and RE_REFUSAL_TEXT.search(cleaned):
        return True
    return False


@dataclass
class ProviderSpec:
    name: str
    base_url: str
    api_key: str
    model: str
    concurrency: int = 8
    qps: float = 0.0
    timeout: float = 120.0
    retries: int = 5
    json_mode: bool = False
    headers: Dict[str, str] = field(default_factory=dict)
    extra_body: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name: str, raw: Dict[str, Any]) -> "ProviderSpec":
        return cls(
            name=name,
            base_url=str(raw["base_url"]).rstrip("/"),
            api_key=str(raw.get("api_key", "none")),
            model=str(raw["model"]),
            concurrency=int(raw.get("concurrency", 8)),
            qps=float(raw.get("qps", 0.0)),
            timeout=float(raw.get("timeout", 120.0)),
            retries=int(raw.get("retries", 5)),
            json_mode=bool(raw.get("json_mode", False)),
            headers=dict(raw.get("headers") or {}),
            extra_body=dict(raw.get("extra_body") or {}),
        )


@dataclass
class UsageStats:
    requests: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    refusals: int = 0
    errors: int = 0

    @property
    def cache_hit_ratio(self) -> float:
        return (self.cached_tokens / self.prompt_tokens * 100.0) if self.prompt_tokens > 0 else 0.0

    def summary(self, name: str) -> str:
        return (
            f"[{name}] 请求: {self.requests:,} | 输入: {self.prompt_tokens:,} tok "
            f"(缓存命中: {self.cached_tokens:,} / {self.cache_hit_ratio:.1f}%) | "
            f"输出: {self.completion_tokens:,} tok | 拒答: {self.refusals} | 异常重试: {self.errors}"
        )


class AsyncRateLimiter:
    def __init__(self, qps: float):
        self.interval = (1.0 / qps) if qps > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_slot = 0.0

    async def acquire(self) -> None:
        if self.interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            if now < self._next_slot:
                await asyncio.sleep(self._next_slot - now)
                now = time.monotonic()
            self._next_slot = max(now, self._next_slot) + self.interval


class ProviderClient:
    def __init__(self, spec: ProviderSpec):
        self.spec = spec
        self.sem = asyncio.Semaphore(max(1, spec.concurrency))
        self.limiter = AsyncRateLimiter(spec.qps)
        self.stats = UsageStats()
        self._client: Any = None
        self._disable_json_mode = False

    async def __aenter__(self) -> "ProviderClient":
        try:
            import httpx
        except ImportError as exc:
            raise SystemExit("缺少依赖 httpx，请先执行: pip install -r requirements.txt") from exc

        headers = {"Content-Type": "application/json"}
        headers.update(self.spec.headers)
        if self.spec.api_key:
            headers["Authorization"] = f"Bearer {self.spec.api_key}"

        limits = httpx.Limits(
            max_connections=max(24, self.spec.concurrency * 2),
            max_keepalive_connections=max(12, self.spec.concurrency),
        )
        self._client = httpx.AsyncClient(
            base_url=self.spec.base_url,
            headers=headers,
            limits=limits,
            timeout=httpx.Timeout(self.spec.timeout, connect=20.0),
            http2=False,
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()

    def _record_usage(self, data: Dict[str, Any]) -> None:
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cached = int(usage.get("prompt_cache_hit_tokens") or 0)
        if cached == 0:
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = int(details.get("cached_tokens") or 0)
        if cached == 0:
            cached = int(usage.get("cache_read_input_tokens") or 0)

        self.stats.prompt_tokens += pt
        self.stats.completion_tokens += ct
        self.stats.cached_tokens += cached

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        expect_json: bool = False,
        check_refusal: bool = True,
    ) -> str:
        assert self._client is not None, "ProviderClient 必须在 async with 上下文中使用"
        last_err: Optional[Exception] = None

        for attempt in range(1, self.spec.retries + 1):
            payload: Dict[str, Any] = {
                "model": self.spec.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if expect_json and self.spec.json_mode and not self._disable_json_mode:
                payload["response_format"] = {"type": "json_object"}
            if self.spec.extra_body:
                payload.update(self.spec.extra_body)

            async with self.sem:
                await self.limiter.acquire()
                try:
                    self.stats.requests += 1
                    resp = await self._client.post(
                        "/chat/completions",
                        content=fast_dumps(payload).encode("utf-8"),
                    )
                    status = resp.status_code
                    body_text = resp.text

                    if status == 400:
                        if RE_CONTENT_FILTER_ERR.search(body_text):
                            self.stats.refusals += 1
                            raise ContentFilterError(f"[{self.spec.name}] 内容安全拦截: {body_text[:200]}")
                        if "response_format" in body_text.lower() and not self._disable_json_mode:
                            self._disable_json_mode = True
                            continue
                        raise RuntimeError(f"[{self.spec.name}] HTTP 400: {body_text[:240]}")

                    if status in (401, 403):
                        if RE_CONTENT_FILTER_ERR.search(body_text):
                            self.stats.refusals += 1
                            raise ContentFilterError(f"[{self.spec.name}] 审核拦截 ({status}): {body_text[:200]}")
                        raise RuntimeError(f"[{self.spec.name}] 鉴权/权限错误 HTTP {status}: {body_text[:200]}")

                    if status == 429 or status >= 500:
                        raise RuntimeError(f"[{self.spec.name}] HTTP {status}: {body_text[:200]}")

                    resp.raise_for_status()
                    data = fast_loads(resp.content)

                    if isinstance(data, dict) and data.get("error"):
                        err_str = str(data["error"])
                        if RE_CONTENT_FILTER_ERR.search(err_str):
                            self.stats.refusals += 1
                            raise ContentFilterError(f"[{self.spec.name}] 中转站审核拦截: {err_str[:200]}")
                        raise RuntimeError(f"[{self.spec.name}] API Error: {err_str[:240]}")

                    self._record_usage(data)
                    choices = data.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"[{self.spec.name}] 响应 choices 为空")

                    choice = choices[0]
                    finish_reason = str(choice.get("finish_reason") or "").lower()
                    if finish_reason in ("content_filter", "safety", "recitation"):
                        self.stats.refusals += 1
                        raise ContentFilterError(f"[{self.spec.name}] finish_reason={finish_reason}")

                    msg = choice.get("message") or {}
                    cleaned = strip_thinking(str(msg.get("content") or ""))

                    if check_refusal and is_refusal_response(cleaned):
                        self.stats.refusals += 1
                        raise ContentFilterError(f"[{self.spec.name}] 触发拒答话术: {cleaned[:120]}")

                    if not cleaned:
                        raise RuntimeError(f"[{self.spec.name}] 返回内容为空")

                    return cleaned

                except ContentFilterError:
                    raise
                except Exception as e:
                    self.stats.errors += 1
                    last_err = e

            backoff = min(30.0, (1.6 ** attempt) + random.uniform(0.2, 1.0))
            await asyncio.sleep(backoff)

        raise RuntimeError(f"[{self.spec.name}] 重试 {self.spec.retries} 次仍失败: {last_err}")


class LLMRouter:
    def __init__(self, providers_cfg: Dict[str, Dict[str, Any]], active_names: Optional[List[str]] = None):
        self.specs: Dict[str, ProviderSpec] = {}
        wanted = set(active_names) if active_names else set(providers_cfg.keys())
        for name, raw in providers_cfg.items():
            if name in wanted:
                self.specs[name] = ProviderSpec.from_dict(name, raw)
        self.clients: Dict[str, ProviderClient] = {}

    async def __aenter__(self) -> "LLMRouter":
        for name, spec in self.specs.items():
            client = ProviderClient(spec)
            await client.__aenter__()
            self.clients[name] = client
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        for client in self.clients.values():
            await client.__aexit__(exc_type, exc, tb)
        self.clients.clear()

    def get(self, name: str) -> ProviderClient:
        if name not in self.clients:
            raise KeyError(f"未激活或不存在的 provider: {name}（可用: {list(self.clients.keys())}）")
        return self.clients[name]

    def print_stats(self) -> None:
        print("---------- API 用量与缓存命中统计 ----------")
        for name, client in self.clients.items():
            if client.stats.requests > 0:
                print("  " + client.stats.summary(name))
        print("--------------------------------------------")


def load_config_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    return fast_loads(p.read_bytes())


def extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    text = strip_thinking(raw_text)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text).strip()

    candidates = [text]
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1 and e > s:
        sub = text[s : e + 1]
        candidates.append(sub)
        candidates.append(re.sub(r",\s*}", "}", sub))

    for cand in candidates:
        try:
            obj = fast_loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None
