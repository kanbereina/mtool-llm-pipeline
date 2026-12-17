#!/usr/bin/env python3
"""
Step 2: MTool 异步分级路由翻译器 (v2 - 多模型通用优化版)
核心特性:
  - System Prompt 全面去除奇幻/RPG硬编码，完全按 config.json 的 game_context 与 instruction 动态生成
  - 默认关闭双桶分流（enable_dual_bucket: false），确保短选项、短回应、日程互动全部享有角色设定卡与前文滑窗
  - 冻结 System Prompt 吃满 DeepSeek / 中转站 KV Prefix Caching
  - 遇到特定文本触发主通道策略拦截或拒答时，二分隔离单条文本并自动切到 fallback_provider 补全
"""

import argparse
import asyncio
import os
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm_router import (
    ContentFilterError,
    LLMRouter,
    extract_json_dict,
    fast_dumps,
    fast_loads,
    load_config_json,
    strip_thinking,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


RE_JAPANESE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\uFF66-\uFF9F\u4E00-\u9FFF]")

RE_FILE_PATH = re.compile(
    r"(?i)(?:^|[\s/\\])[\w\-./\\]+\.(?:png|jpe?g|webp|bmp|gif|ogg|m4a|wav|mp3|mp4|webm|json|js|ts|rpgmvo|rpgmvp|ttf|otf|woff2?|csv|txt|xml|yaml|yml|fx|shader|dll|exe)$"
    r"|^(?:https?://|data/|img/|audio/|movies/|fonts/|js/|plugins/|maps/)"
)

RE_CODE_SNIPPET = re.compile(
    r"(?:^\s*(?:\$game|\$data|this\.|SceneManager|AudioManager|Graphics\.|Input\.|TouchInput\.|ConfigManager|DataManager|ImageManager|SoundManager|StorageManager|BattleManager|TextManager|PluginManager|Window_|Scene_|Sprite_|Game_))|"
    r"(?:^\s*(?:var |let |const |function\s*\(|if\s*\(|else\s*\{|for\s*\(|while\s*\(|return\b|switch\s*\(|//|/\*))|"
    r"(?:===|!==|=>|\&\&|\|\|)"
)

RE_CONTROL_CODES = re.compile(
    r"(?:\\[A-Za-z]+\[\d*\]"
    r"|\\[A-Za-z]+<[^>]*>"
    r"|\\[\.\|\!\>\<\^\$\\nrt\{\}]"
    r"|<[^<>]{1,60}>"
    r"|%\d+|%[sdif]"
    r"|\{[\w\d_:-]{0,30}\}"
    r"|\[[A-Za-z0-9_:=,\s-]{1,40}\])"
)

DEFAULT_SYSTEM_UI_EXACT = {
    "GameFont", "VL Gothic", "VL PGothic", "M+ 1m", "M+ 1p", "MS Gothic",
    "MS PGothic", "MS Mincho", "Meiryo", "メイリオ", "游ゴシック", "游明朝",
    "ＭＳ ゴシック", "ＭＳ Ｐゴシック", "ＭＳ 明朝", "ヒラギノ角ゴ",
    "HP", "MP", "TP", "EXP", "LV", "Lv", "ATK", "DEF", "MAT", "MDF", "AGI", "LUK",
    "OK", "NG", "ON", "OFF", "BGM", "BGS", "ME", "SE", "FPS", "CPU", "GPU",
    "WebGL", "Canvas", "Shift", "Ctrl", "Alt", "Tab", "Esc", "Enter",
    "テスト", "ダミー", "未使用", "予備", "仮", "デバッグ", "なし", "無し",
}

DEFAULT_SYSTEM_UI_PATTERNS = [
    re.compile(r"^[\s\-=_~*#+/\\|.,:;!?！？。、・「」『』（）()\[\]【】<>《》0-9０-９%％$￥¥♡♥♪]+$"),
    re.compile(r"^[=\-_*■□◆◇★☆▼▲●○]{2,}.*[=\-_*■□◆◇★☆▼▲●○]{2,}$"),
    re.compile(r"^(?:EV|MAP|Map|Switch|Var|Actor|Item|Skill|Weapon|Armor|Enemy|Troop|State|Anim|CommonEvent)\s*\d+$", re.I),
    re.compile(r"^(?:※|\/\/|#)\s*(?:未使用|予備|システム|デバッグ|テスト|設定|プラグイン|コモン)"),
    re.compile(r"^(?:rgba?|hsla?)\s*\([^)]+\)$", re.I),
    re.compile(r"^#[0-9a-fA-F]{3,8}$"),
    re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+$"),
    re.compile(r"^[A-Z0-9_]{2,}$"),
]

RE_DIALOGUE_HINT = re.compile(r"[「」『』【】♡♥♪]|。\s*$|[！？!?…]\s*$|\n")


class TextFilterAndRouter:
    def __init__(
        self,
        require_japanese: bool = True,
        extra_patterns: Optional[List[str]] = None,
        short_max_chars: int = 0,
    ):
        self.require_japanese = require_japanese
        self.extra_regexes = [re.compile(p) for p in (extra_patterns or []) if p.strip()]
        self.short_max_chars = short_max_chars

    def classify(self, text: str) -> Tuple[str, str]:
        if not isinstance(text, str):
            return "skip", "non_string"
        stripped = text.strip()
        if not stripped:
            return "skip", "empty"
        if stripped in DEFAULT_SYSTEM_UI_EXACT:
            return "skip", "system_ui_exact"
        if RE_FILE_PATH.search(stripped):
            return "skip", "file_or_url"
        if RE_CODE_SNIPPET.search(stripped):
            return "skip", "code_snippet"
        for pat in DEFAULT_SYSTEM_UI_PATTERNS:
            if pat.match(stripped):
                return "skip", "system_ui_pattern"
        for pat in self.extra_regexes:
            if pat.search(stripped):
                return "skip", "custom_skip"

        cleaned = RE_CONTROL_CODES.sub("", stripped).strip()
        if not cleaned:
            return "skip", "control_codes_only"

        if self.require_japanese:
            if not RE_JAPANESE.search(cleaned):
                return "skip", "no_japanese"
        else:
            if not re.search(r"[A-Za-z\u3040-\u30FF\u4E00-\u9FFF]", cleaned):
                return "skip", "no_letters"

        if self.short_max_chars > 0 and len(cleaned) <= self.short_max_chars and not RE_DIALOGUE_HINT.search(stripped):
            return "short", "short_ui_or_item"
        return "story", "dialogue_or_event"


def load_glossary_dict(path: Optional[Path]) -> Dict[str, str]:
    if not path or not path.exists():
        return {}
    if path.suffix.lower() == ".json":
        raw = fast_loads(path.read_bytes())
        return {str(k): str(v) for k, v in raw.items() if k and v}
    glossary: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sep in ("=", "\t", "->", ":"):
                if sep in line:
                    k, v = line.split(sep, 1)
                    if k.strip() and v.strip():
                        glossary[k.strip()] = v.strip()
                    break
    return glossary


def load_skip_file(path: Optional[Path]) -> List[str]:
    if not path or not path.exists():
        return []
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def build_frozen_system_prompt(
    bucket: str,
    game_context: str,
    glossary: Dict[str, str],
    bible_text: str,
    instruction: str,
    max_cached_terms: int = 200,
) -> str:
    """
    构造 100% 静态冻结的 System Prompt，确保 DeepSeek / 中转站 KV Prefix Cache 命中率最大化。
    """
    if bucket == "short":
        parts = [
            f"你是专业日本游戏中文化本地化译者（当前项目题材：{game_context}），当前负责翻译简短界面词条、物品、地点、服装与状态名。",
            "硬性规则：",
            "1. 严格输出合法 JSON 对象，保持所有数字 key 完全不变，仅翻译 value 为自然简练的中文。",
            r"2. 严格原样保留所有游戏控制符、转义符、标签与占位符（如 \n、\C[n]、\V[n]、\N[n]、\I[n]、%1、{0}、<...> 等）。",
            "3. 译词贴合现代日常中文与游戏界面习惯，不加多余解释。",
        ]
    else:
        parts = [
            f"你是资深日本游戏中文化本地化译者（当前项目题材：{game_context}）。",
            "硬性规则：",
            "1. 严格输出合法 JSON 对象，保持所有数字 key 完全不变，仅翻译 value。",
            "2. 忠实原意与情绪张力，消除生硬直译与翻译腔；结合前文语境自然补全日语省略的主语和宾语。",
            r"3. 严格原样保留所有游戏控制符、转义符、换行符、尖括号标签、情感符号（如 ♡、♥、♪）和占位符（\n、\r、\C[n]、\V[n]、\N[n]、\I[n]、%1、{0}、<...> 等）。",
            "4. 若输入附带【前文参考】，仅用于理解人称、情绪与承接关系，绝对不要把前文翻译输出到 JSON 中。",
        ]

    if instruction.strip():
        parts.append(f"5. 风格与语境要求：{instruction.strip()}")

    if bible_text.strip() and bucket == "story":
        parts.append("\n" + bible_text.strip())

    if glossary:
        items = list(glossary.items())[:max_cached_terms]
        glossary_block = "\n".join(f"{k}={v}" for k, v in items)
        parts.append(f"\n【核心术语对照表（严格遵守）】\n{glossary_block}")

    return "\n".join(parts)


def post_process_translation(src: str, dst: str) -> str:
    if not dst:
        return src
    dst = strip_thinking(dst)
    if "\\" in src and "＼" in dst:
        dst = re.sub(r"＼([A-Za-z\.!\|\>\<\^\$\\nrt])", r"\\\1", dst)
    if re.search(r"%\d+", src) and "％" in dst:
        dst = re.sub(r"％(\d+)", r"%\1", dst)

    lead_nl = len(src) - len(src.lstrip("\n"))
    trail_nl = len(src) - len(src.rstrip("\n"))
    core = dst.strip("\n")
    return ("\n" * lead_nl) + core + ("\n" * trail_nl)


@dataclass
class TranslationJob:
    bucket: str
    items: List[str]
    prev_context: List[str]


def build_jobs(
    keys: List[str],
    bucket: str,
    max_items: int,
    max_chars: int,
    context_window: int = 0,
) -> List[TranslationJob]:
    jobs: List[TranslationJob] = []
    cur: List[str] = []
    cur_chars = 0
    seen_history: List[str] = []

    def flush(batch_items: List[str]) -> None:
        prev = seen_history[-context_window:] if context_window > 0 else []
        jobs.append(TranslationJob(bucket=bucket, items=batch_items, prev_context=prev))
        seen_history.extend(batch_items)

    for k in keys:
        k_len = len(k)
        if k_len >= max_chars:
            if cur:
                flush(cur)
                cur, cur_chars = [], 0
            flush([k])
            continue
        if cur and (len(cur) >= max_items or cur_chars + k_len > max_chars):
            flush(cur)
            cur, cur_chars = [], 0
        cur.append(k)
        cur_chars += k_len

    if cur:
        flush(cur)
    return jobs


class HybridTranslator:
    def __init__(
        self,
        router: LLMRouter,
        system_prompts: Dict[str, str],
        bucket_providers: Dict[str, str],
        fallback_provider: Optional[str],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        self.router = router
        self.system_prompts = system_prompts
        self.bucket_providers = bucket_providers
        self.fallback_provider = fallback_provider
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.fallback_count = 0

    async def _translate_single(
        self,
        text: str,
        bucket: str,
        prev_context: List[str],
        provider_name: str,
        allow_fallback: bool = True,
    ) -> str:
        client = self.router.get(provider_name)
        ctx_block = ""
        if prev_context and bucket == "story":
            ctx_block = "【前文参考（勿翻译）】\n" + "\n".join(prev_context[-4:]) + "\n\n"
        user_msg = (
            f"{ctx_block}请将以下单条日文游戏文本翻译为自然中文，严格保留控制符与情感符号，只输出译文：\n\n{text}"
        )
        try:
            raw = await client.chat(
                messages=[
                    {"role": "system", "content": self.system_prompts[bucket]},
                    {"role": "user", "content": user_msg},
                ],
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=min(self.max_tokens, 2048),
                expect_json=False,
                check_refusal=True,
            )
            return post_process_translation(text, raw)
        except ContentFilterError:
            if allow_fallback and self.fallback_provider and self.fallback_provider != provider_name:
                self.fallback_count += 1
                return await self._translate_single(
                    text, bucket, prev_context, self.fallback_provider, allow_fallback=False
                )
            return text
        except Exception:
            if allow_fallback and self.fallback_provider and self.fallback_provider != provider_name:
                self.fallback_count += 1
                try:
                    return await self._translate_single(
                        text, bucket, prev_context, self.fallback_provider, allow_fallback=False
                    )
                except Exception:
                    return text
            return text

    async def translate_items(
        self,
        items: List[str],
        bucket: str,
        prev_context: List[str],
        provider_name: Optional[str] = None,
    ) -> Dict[str, str]:
        if not items:
            return {}
        prov = provider_name or self.bucket_providers[bucket]

        if len(items) == 1:
            dst = await self._translate_single(items[0], bucket, prev_context, prov, allow_fallback=True)
            return {items[0]: dst}

        client = self.router.get(prov)
        indexed = {str(i): s for i, s in enumerate(items)}
        payload_json = fast_dumps(indexed, indent=False)

        ctx_block = ""
        if prev_context and bucket == "story":
            ctx_block = "【前文参考（仅用于理解语境与人称，禁止输出）】\n" + "\n".join(prev_context) + "\n\n"

        user_msg = (
            f"{ctx_block}【待翻译 JSON】\n{payload_json}\n\n"
            "请严格输出同等数字 key 结构的 JSON，只输出 JSON。"
        )

        results: Dict[str, str] = {}
        missing: List[str] = []

        try:
            raw = await client.chat(
                messages=[
                    {"role": "system", "content": self.system_prompts[bucket]},
                    {"role": "user", "content": user_msg},
                ],
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                expect_json=True,
                check_refusal=True,
            )
            parsed = extract_json_dict(raw)
        except ContentFilterError:
            mid = len(items) // 2
            left, right = await asyncio.gather(
                self.translate_items(items[:mid], bucket, prev_context, prov),
                self.translate_items(items[mid:], bucket, prev_context + items[:mid][-4:], prov),
            )
            results.update(left)
            results.update(right)
            return results
        except Exception:
            parsed = None

        if parsed:
            for i, src in enumerate(items):
                val = parsed.get(str(i))
                if isinstance(val, str) and val.strip():
                    results[src] = post_process_translation(src, val)
                else:
                    missing.append(src)
        else:
            missing = list(items)

        if missing:
            if len(missing) == len(items):
                mid = len(missing) // 2
                left, right = await asyncio.gather(
                    self.translate_items(missing[:mid], bucket, prev_context, prov),
                    self.translate_items(missing[mid:], bucket, prev_context, prov),
                )
                results.update(left)
                results.update(right)
            else:
                sub = await self.translate_items(missing, bucket, prev_context, prov)
                results.update(sub)

        return results


def atomic_save_json(data: Dict[str, str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(fast_dumps(data, indent=True), encoding="utf-8")
    os.replace(tmp, output_path)


def load_checkpoint(ckpt_path: Path) -> Dict[str, str]:
    done: Dict[str, str] = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = fast_loads(line)
                if isinstance(rec, dict) and "k" in rec and "v" in rec:
                    done[rec["k"]] = rec["v"]
            except Exception:
                continue
    return done


async def run_translate(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    cfg = load_config_json(args.config)
    t_cfg = cfg["translate"]
    game_context = str(cfg.get("worldbuild", {}).get("game_context", "现代日本日常剧情与角色互动模拟游戏"))

    story_prov = args.story_provider or t_cfg["story_provider"]
    short_prov = args.short_provider or t_cfg.get("short_provider", story_prov)
    fallback_prov = t_cfg.get("fallback_provider") or None
    split_enabled = bool(t_cfg.get("enable_dual_bucket", False)) and (short_prov != story_prov)

    print(f"[翻译 1/4] 加载 MTool JSON: {args.input} ...")
    raw_bytes = args.input.read_bytes()
    data: Dict[str, str] = fast_loads(raw_bytes)
    if not isinstance(data, dict):
        raise ValueError("输入 JSON 顶层必须是字典结构 {\"原文\": \"原文\"}")
    print(f"          共 {len(data):,} 条记录 ({len(raw_bytes) / (1024 * 1024):.2f} MB)")

    ckpt_path = args.output.with_suffix(args.output.suffix + ".ckpt.jsonl")
    ckpt = load_checkpoint(ckpt_path)
    if ckpt:
        for k, v in ckpt.items():
            if k in data:
                data[k] = v
        print(f"          从断点恢复 {len(ckpt):,} 条已翻译记录")

    skip_patterns = load_skip_file(args.skip_file)
    classifier = TextFilterAndRouter(
        require_japanese=not t_cfg.get("translate_non_jp", False),
        extra_patterns=skip_patterns,
        short_max_chars=int(t_cfg.get("short_max_chars", 6)) if split_enabled else 0,
    )

    skip_stats: Dict[str, int] = {}
    short_keys: List[str] = []
    story_keys: List[str] = []

    for k, v in data.items():
        if not args.retranslate and isinstance(v, str) and v != k and v.strip():
            skip_stats["already_translated"] = skip_stats.get("already_translated", 0) + 1
            continue
        bucket, reason = classifier.classify(k)
        if bucket == "skip":
            skip_stats[reason] = skip_stats.get(reason, 0) + 1
        elif bucket == "short":
            short_keys.append(k)
        else:
            story_keys.append(k)

    total_todo = len(short_keys) + len(story_keys)
    print("[翻译 2/4] 过滤与分流统计:")
    print(f"          主力剧情通道 [story -> {story_prov}]: {len(story_keys):,} 条")
    if split_enabled:
        print(f"          轻量词条通道 [short -> {short_prov}]: {len(short_keys):,} 条")
    else:
        print("          双桶分流: 已关闭（全部文本统一享有角色设定卡与前文滑窗）")
    if fallback_prov:
        print(f"          拒答兜底通道 [fallback -> {fallback_prov}]")
    for reason, cnt in sorted(skip_stats.items(), key=lambda x: -x[1]):
        print(f"          跳过 [{reason}]: {cnt:,}")

    if args.dry_run:
        print("\n[Dry-Run 样本预览]")
        print("  --- 主力通道样本 (前 10 条) ---")
        for s in story_keys[:10]:
            print(f"    {s!r}")
        if short_keys:
            print("  --- 轻量通道样本 (前 8 条) ---")
            for s in short_keys[:8]:
                print(f"    {s!r}")
        return

    if total_todo == 0:
        print("          无新增待翻译条目，直接保存。")
        atomic_save_json(data, args.output)
        return

    glossary = load_glossary_dict(args.glossary)
    bible_text = args.bible.read_text(encoding="utf-8-sig") if (args.bible and args.bible.exists()) else ""
    max_cached_terms = int(t_cfg.get("max_cached_terms", 200))

    system_prompts = {
        "story": build_frozen_system_prompt(
            "story", game_context, glossary, bible_text, str(t_cfg.get("instruction", "")), max_cached_terms
        ),
        "short": build_frozen_system_prompt(
            "short", game_context, glossary, "", str(t_cfg.get("short_instruction", "")), max_cached_terms
        ),
    }

    story_jobs = build_jobs(
        story_keys,
        bucket="story",
        max_items=int(t_cfg.get("story_batch_size", 40)),
        max_chars=int(t_cfg.get("story_batch_chars", 2400)),
        context_window=int(t_cfg.get("context_window", 8)),
    )
    short_jobs = build_jobs(
        short_keys,
        bucket="short",
        max_items=int(t_cfg.get("short_batch_size", 30)),
        max_chars=int(t_cfg.get("short_batch_chars", 900)),
        context_window=0,
    )
    all_jobs = story_jobs + short_jobs

    active_providers = list(dict.fromkeys([p for p in (story_prov, short_prov, fallback_prov) if p]))
    print(
        f"[翻译 3/4] 启动异步翻译 | 剧情批: {len(story_jobs):,} | 轻量批: {len(short_jobs):,} | "
        f"滑窗: {int(t_cfg.get('context_window', 8))} 句 | 冻结术语: {min(len(glossary), max_cached_terms)} | 角色卡: {'ON' if bible_text else 'OFF'}"
    )

    stop_event = asyncio.Event()

    def _on_stop():
        if not stop_event.is_set():
            print("\n收到中断信号，等待当前进行中的批次完成后安全落盘...")
            stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_: _on_stop())

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_path.open("a", encoding="utf-8", buffering=1)
    write_lock = asyncio.Lock()
    pbar = tqdm(total=total_todo, desc="Translating", unit="line") if tqdm else None
    translated_count = 0
    done_batches = 0
    save_every = int(t_cfg.get("save_interval_batches", 50))

    try:
        async with LLMRouter(cfg["providers"], active_names=active_providers) as router:
            engine = HybridTranslator(
                router=router,
                system_prompts=system_prompts,
                bucket_providers={"story": story_prov, "short": short_prov},
                fallback_provider=fallback_prov,
                temperature=float(t_cfg.get("temperature", 0.25)),
                top_p=float(t_cfg.get("top_p", 0.95)),
                max_tokens=int(t_cfg.get("max_tokens", 4096)),
            )

            used_primary = {story_prov, short_prov} if split_enabled else {story_prov}
            worker_num = max(1, sum(router.get(p).spec.concurrency for p in used_primary))
            queue: asyncio.Queue[Optional[TranslationJob]] = asyncio.Queue()
            for j in all_jobs:
                queue.put_nowait(j)
            for _ in range(worker_num):
                queue.put_nowait(None)

            async def worker() -> None:
                nonlocal translated_count, done_batches
                while not stop_event.is_set():
                    job = await queue.get()
                    if job is None:
                        queue.task_done()
                        break
                    try:
                        res = await engine.translate_items(job.items, job.bucket, job.prev_context)
                        async with write_lock:
                            lines = []
                            for src, dst in res.items():
                                data[src] = dst
                                lines.append(fast_dumps({"k": src, "v": dst}))
                            if lines:
                                ckpt_file.write("\n".join(lines) + "\n")
                            translated_count += len(res)
                            done_batches += 1
                            if pbar:
                                pbar.update(len(res))
                            if done_batches % save_every == 0:
                                atomic_save_json(data, args.output)
                    finally:
                        queue.task_done()

            await asyncio.gather(*(asyncio.create_task(worker()) for _ in range(worker_num)))
            if pbar:
                pbar.close()
                pbar = None
            router.print_stats()
            if engine.fallback_count > 0:
                print(f"          共有 {engine.fallback_count} 条触发审核/异常并已自动切到 [{fallback_prov}] 补全。")
    finally:
        if pbar:
            pbar.close()
        ckpt_file.close()
        print(f"[翻译 4/4] 原子保存结果至: {args.output} ...")
        atomic_save_json(data, args.output)

    elapsed = time.monotonic() - t0
    print(f"          完成！本次翻译 {translated_count:,} 条，耗时 {elapsed:.1f}s ({translated_count / max(0.1, elapsed):.1f} 条/秒)。")


def main() -> None:
    parser = argparse.ArgumentParser(description="MTool 异步分级路由翻译器 v2")
    parser.add_argument("input", type=Path, help="MTool 原始 JSON")
    parser.add_argument("-o", "--output", type=Path, required=True, help="译文输出 JSON")
    parser.add_argument("-c", "--config", type=Path, default=Path("config.json"), help="配置文件路径")
    parser.add_argument("--story-provider", default=None, help="临时覆盖主力 provider")
    parser.add_argument("--short-provider", default=None, help="临时覆盖轻量桶 provider")
    parser.add_argument("--glossary", type=Path, default=None, help="术语表路径")
    parser.add_argument("--bible", type=Path, default=None, help="角色设定卡路径")
    parser.add_argument("--skip-file", type=Path, default=None, help="自定义跳过正则文件")
    parser.add_argument("--retranslate", action="store_true", help="强制重译已翻译条目")
    parser.add_argument("--dry-run", action="store_true", help="仅预览分流与过滤统计")

    args = parser.parse_args()
    asyncio.run(run_translate(args))


if __name__ == "__main__":
    main()
