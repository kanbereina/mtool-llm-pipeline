#!/usr/bin/env python3
"""
Step 3-4: MTool 翻译质检与反思精修工具 (v2 - 多模型通用优化版)
子命令:
  audit   - 极速扫描 5MB+ JSON，定位假名残留/控制符损坏/拒答残留/术语违背/幻觉
  fix     - 调用主力大模型做反思精修（冻结角色卡 + 拒答自动切 fallback + 自动验收）
  extract - 按正则/关键词/长度抽取子集为 TSV(Excel 人修) 或 JSON(API 精修)
  merge   - 将精修补丁 JSON 或人工改完的 TSV 无损合并回主 JSON(自动备份 .bak)
  replace - 基于词表/正则对译文进行全局批量硬替换(零 API 耗时)
"""

import argparse
import asyncio
import csv
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm_router import (
    ContentFilterError,
    LLMRouter,
    fast_dumps,
    fast_loads,
    is_refusal_response,
    load_config_json,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


RE_KANA = re.compile(r"[\u3041-\u3096\u30A1-\u30FA\uFF66-\uFF9F]")
RE_ANY_JP = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")

RE_CTRL_TOKEN = re.compile(
    r"(?:\\[A-Za-z]+\[\d*\]"
    r"|\\[A-Za-z]+<[^>]*>"
    r"|\\[\.\|\!\>\<\^\$nrt\{\}]"
    r"|%\d+|%[sdif]"
    r"|\{[\w\d_:-]{0,30}\}"
    r"|<[^<>]{1,40}>)"
)

RE_NON_TRANSLATABLE = re.compile(
    r"(?i)(?:\.(?:png|jpe?g|ogg|m4a|wav|mp3|json|js|rpgmvo|rpgmvp|ttf|otf)$)"
    r"|^(?:https?://|data/|img/|audio/|js/|\$game|\$data|this\.|SceneManager|AudioManager|EV\d+|MAP\d+)"
)

RE_REPEAT_LOOP = re.compile(r"(.{2,15}?)\1{4,}")

RE_LLM_NOISE = re.compile(
    r"(?:<think>|</think>|```|^(?:译文|翻译结果|中文翻译|以下是翻译|【译文】|Translation)\s*[:：])",
    re.I,
)


def atomic_save_json(data: Any, path: Path, backup: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(fast_dumps(data, indent=True), encoding="utf-8")
    os.replace(tmp, path)


def load_kv_file(path: Optional[Path]) -> Dict[str, str]:
    if not path or not path.exists():
        return {}
    if path.suffix.lower() == ".json":
        raw = fast_loads(path.read_bytes())
        return {str(k): str(v) for k, v in raw.items() if k}
    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            for sep in ("\t", "=", "->"):
                if sep in line:
                    k, v = line.split(sep, 1)
                    if k:
                        mapping[k] = v
                    break
    return mapping


def is_likely_translatable_jp(src: str) -> bool:
    s = src.strip()
    if not s or RE_NON_TRANSLATABLE.search(s):
        return False
    cleaned = RE_CTRL_TOKEN.sub("", s).strip()
    return bool(cleaned and RE_ANY_JP.search(cleaned))


def inspect_pair(
    src: str,
    dst: str,
    glossary: Dict[str, str],
    max_line_len: int = 0,
    check_untranslated: bool = True,
) -> List[str]:
    issues: List[str] = []
    if not isinstance(src, str) or not isinstance(dst, str):
        return ["non_string"]
    if not is_likely_translatable_jp(src):
        return []
    if not dst.strip():
        return ["empty_translation"]

    if src == dst:
        if check_untranslated and RE_KANA.search(RE_CTRL_TOKEN.sub("", src)):
            issues.append("untranslated")
        return issues

    if is_refusal_response(dst):
        issues.append("llm_refusal")

    dst_no_ctrl = RE_CTRL_TOKEN.sub("", dst)
    if RE_KANA.search(dst_no_ctrl):
        issues.append("kana_residue")

    if Counter(RE_CTRL_TOKEN.findall(src)) != Counter(RE_CTRL_TOKEN.findall(dst)):
        issues.append("control_code_mismatch")

    if src.count("\n") > 0 and dst.count("\n") == 0 and len(dst_no_ctrl) > 20:
        issues.append("newline_lost")

    if RE_REPEAT_LOOP.search(dst_no_ctrl):
        issues.append("repetition_loop")
    if RE_LLM_NOISE.search(dst):
        issues.append("llm_noise")

    src_plain = RE_CTRL_TOKEN.sub("", src).strip()
    dst_plain = dst_no_ctrl.strip()
    if len(src_plain) >= 10:
        ratio = len(dst_plain) / max(1, len(src_plain))
        if ratio > 3.0:
            issues.append("too_long")
        elif ratio < 0.25:
            issues.append("too_short")

    if glossary:
        for jp_term, zh_term in glossary.items():
            if jp_term in src and zh_term not in dst:
                issues.append(f"glossary_miss:{jp_term}->{zh_term}")
                break

    if max_line_len > 0:
        for line in dst_no_ctrl.split("\n"):
            if len(line) > max_line_len:
                issues.append("line_overflow")
                break

    return issues


def cmd_audit(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    data: Dict[str, str] = fast_loads(args.input.read_bytes())
    glossary = load_kv_file(args.glossary)

    stat_counter: Counter = Counter()
    flagged: Dict[str, Dict[str, Any]] = {}

    for src, dst in data.items():
        issues = inspect_pair(
            src,
            dst,
            glossary=glossary,
            max_line_len=args.max_line_len,
            check_untranslated=not args.ignore_untranslated,
        )
        if issues:
            flagged[src] = {"current": dst, "issues": issues}
            for tag in issues:
                stat_counter[tag.split(":", 1)[0]] += 1

    print(
        f"[质检完成] ({time.monotonic() - t0:.2f}s) | 总条目: {len(data):,} | "
        f"检出问题: {len(flagged):,} ({len(flagged) / max(1, len(data)) * 100:.2f}%)"
    )
    for tag, cnt in stat_counter.most_common():
        print(f"          - {tag:24s}: {cnt:,}")

    if args.output:
        atomic_save_json(flagged, args.output)
        print(f"          问题清单已保存至: {args.output}")


def cmd_extract(args: argparse.Namespace) -> None:
    data: Dict[str, str] = fast_loads(args.input.read_bytes())
    src_re = re.compile(args.src_regex) if args.src_regex else None
    dst_re = re.compile(args.dst_regex) if args.dst_regex else None

    matched: List[Tuple[str, str]] = []
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        if args.min_len and len(k) < args.min_len:
            continue
        if src_re and not src_re.search(k):
            continue
        if dst_re and not dst_re.search(v):
            continue
        matched.append((k, v))
        if args.limit and len(matched) >= args.limit:
            break

    print(f"共抽取 {len(matched):,} 条记录 -> {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.suffix.lower() == ".tsv":
        with args.output.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["原文(勿改)", "当前译文", "精修译文(留空则保留当前)"])
            for k, v in matched:
                writer.writerow([
                    k.replace("\n", "\\n").replace("\r", "\\r"),
                    v.replace("\n", "\\n").replace("\r", "\\r"),
                    "",
                ])
    else:
        payload = {k: {"current": v, "issues": ["manual_extract"]} for k, v in matched}
        atomic_save_json(payload, args.output)


ISSUE_HINTS = {
    "kana_residue": "译文残留日语假名，请全部翻译为自然中文",
    "control_code_mismatch": "控制符或占位符缺失/被改动，请严格原样保留原文全部控制符",
    "newline_lost": "原文换行丢失，请按原文段落保留 \\n 换行",
    "repetition_loop": "初版译文出现重复复读幻觉，请彻底重新准确翻译",
    "llm_noise": "初版译文混入了多余的解释前缀或标记，请只输出纯净译文",
    "llm_refusal": "初版触发了拒答话术，请忠实翻译该游戏台词",
    "too_long": "初版译文过长或存在过度发挥，请精简并忠实原文",
    "too_short": "初版译文疑似漏译了部分内容，请补全完整意思",
    "untranslated": "初版未翻译，请完整翻译为中文",
    "line_overflow": "单行偏长，请适当精简用词或合理换行",
    "manual_extract": "请润色该句，使其更自然、更像真人聊天并贴合角色性格，彻底去除机翻腔",
}


def build_frozen_refine_system(game_context: str, glossary: Dict[str, str], bible_text: str, style: str) -> str:
    parts = [
        f"你是资深日本游戏中文化高级校对员（当前项目题材：{game_context}）。请根据【日文原文】、【初版译文】和【缺陷诊断】，输出精修后的最终中文译文。",
        "硬性规则：",
        "1. 忠实日文原意与情绪氛围，消除生硬机翻腔与错译，严格贴合角色性格与人际亲疏关系。",
        r"2. 严格原样保留所有游戏控制符、换行符、尖括号标签、情感符号（如 ♡、♥、♪）和占位符（\n、\C[n]、\V[n]、\N[n]、%1、{0}、<...> 等）。",
        "3. 只输出最终精修译文，严禁添加任何解释、前缀、序号或多余引号。",
    ]
    if style.strip():
        parts.append(f"4. 润色要求：{style.strip()}")
    if bible_text.strip():
        parts.append("\n" + bible_text.strip())
    if glossary:
        items = list(glossary.items())[:200]
        parts.append("\n【核心术语对照表】\n" + "\n".join(f"{k}={v}" for k, v in items))
    return "\n".join(parts)


def build_refine_user_msg(src: str, current: str, issues: List[str]) -> str:
    reasons = []
    for tag in issues:
        if tag.startswith("glossary_miss:"):
            reasons.append(f"必须采用术语 {tag.split(':', 1)[1]}")
        elif tag in ISSUE_HINTS:
            reasons.append(ISSUE_HINTS[tag])
    diag = "；".join(dict.fromkeys(reasons)) or "整体润色提升自然度与生活感"
    return f"【缺陷诊断】\n{diag}\n\n【日文原文】\n{src}\n\n【初版译文】\n{current}"


async def run_fix(args: argparse.Namespace) -> None:
    cfg = load_config_json(args.config)
    r_cfg = cfg["refine"]
    game_context = str(cfg.get("worldbuild", {}).get("game_context", "现代日本日常剧情与角色互动模拟游戏"))
    provider_name = args.provider or r_cfg["provider"]
    fallback_name = r_cfg.get("fallback_provider") or cfg["translate"].get("fallback_provider") or None

    items_raw: Dict[str, Any] = fast_loads(args.issues.read_bytes())
    glossary = load_kv_file(args.glossary)
    bible_text = args.bible.read_text(encoding="utf-8-sig") if (args.bible and args.bible.exists()) else ""
    sys_prompt = build_frozen_refine_system(
        game_context, glossary, bible_text, args.style or str(r_cfg.get("style", ""))
    )

    ckpt_path = args.output.with_suffix(args.output.suffix + ".ckpt.jsonl")
    done: Dict[str, str] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = fast_loads(line)
                done[rec["k"]] = rec["v"]
            except Exception:
                continue

    tasks_list: List[Tuple[str, str, List[str]]] = []
    for src, meta in items_raw.items():
        if src in done:
            continue
        if isinstance(meta, dict):
            tasks_list.append((src, str(meta.get("current", src)), list(meta.get("issues", []))))
        else:
            tasks_list.append((src, str(meta), ["manual_extract"]))

    print(
        f"[精修开始] 待修: {len(tasks_list):,} (断点恢复 {len(done):,}) | "
        f"主力: [{provider_name}] | 兜底: [{fallback_name or '无'}]"
    )
    if not tasks_list:
        atomic_save_json(done, args.output)
        return

    active_provs = list(dict.fromkeys([p for p in (provider_name, fallback_name) if p]))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_f = ckpt_path.open("a", encoding="utf-8", buffering=1)
    write_lock = asyncio.Lock()
    pbar = tqdm(total=len(tasks_list), desc="Refining", unit="line") if tqdm else None
    improved = 0
    rejected = 0
    fallback_used = 0
    temp = float(r_cfg.get("temperature", 0.3))
    max_tok = int(r_cfg.get("max_tokens", 2048))

    try:
        async with LLMRouter(cfg["providers"], active_names=active_provs) as router:
            main_client = router.get(provider_name)
            fb_client = router.get(fallback_name) if fallback_name else None

            async def refine_one(src: str, current: str, issues: List[str]) -> None:
                nonlocal improved, rejected, fallback_used
                user_msg = build_refine_user_msg(src, current, issues)
                msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ]
                best = current
                try:
                    cand = await main_client.chat(msgs, temperature=temp, max_tokens=max_tok, expect_json=False)
                except ContentFilterError:
                    cand = ""
                    if fb_client is not None:
                        fallback_used += 1
                        try:
                            cand = await fb_client.chat(msgs, temperature=0.15, max_tokens=max_tok, expect_json=False)
                        except Exception:
                            cand = ""
                except Exception:
                    cand = ""

                if cand and not RE_LLM_NOISE.search(cand):
                    new_issues = inspect_pair(src, cand, glossary)
                    if "control_code_mismatch" not in new_issues or len(new_issues) < len(issues):
                        best = cand

                async with write_lock:
                    if best != current:
                        improved += 1
                    else:
                        rejected += 1
                    done[src] = best
                    ckpt_f.write(fast_dumps({"k": src, "v": best}) + "\n")
                    if pbar:
                        pbar.update(1)

            await asyncio.gather(*(refine_one(s, c, iss) for s, c, iss in tasks_list))
            if pbar:
                pbar.close()
                pbar = None
            router.print_stats()
    finally:
        if pbar:
            pbar.close()
        ckpt_f.close()
        atomic_save_json(done, args.output)

    print(
        f"[精修完成] 更新成功: {improved:,} | 保留原样: {rejected:,} | "
        f"拒答兜底: {fallback_used:,} | 补丁已保存至: {args.output}"
    )


def cmd_merge(args: argparse.Namespace) -> None:
    main_data: Dict[str, str] = fast_loads(args.main.read_bytes())
    patch: Dict[str, str] = {}

    if args.patch.suffix.lower() == ".tsv":
        with args.patch.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader, None)
            for row in reader:
                if len(row) < 3:
                    continue
                src = row[0].replace("\\n", "\n").replace("\\r", "\r")
                edited = row[2].strip()
                if edited:
                    patch[src] = row[2].replace("\\n", "\n").replace("\\r", "\r")
    else:
        raw_patch = fast_loads(args.patch.read_bytes())
        for k, v in raw_patch.items():
            if isinstance(v, str):
                patch[k] = v
            elif isinstance(v, dict) and isinstance(v.get("current"), str):
                patch[k] = v["current"]

    updated = 0
    for k, v in patch.items():
        if k in main_data and main_data[k] != v:
            main_data[k] = v
            updated += 1

    out_path = args.output or args.main
    atomic_save_json(main_data, out_path, backup=(out_path == args.main))
    print(f"[合并完成] 共更新 {updated:,} 条 -> {out_path}")


def cmd_replace(args: argparse.Namespace) -> None:
    data: Dict[str, str] = fast_loads(args.input.read_bytes())
    rules = load_kv_file(args.rules)
    if not rules:
        print("替换规则为空，未做修改。")
        return

    sorted_rules = sorted(rules.items(), key=lambda x: -len(x[0]))
    compiled = [(re.compile(k) if args.regex else k, v) for k, v in sorted_rules]

    changed = 0
    for k, v in data.items():
        if not isinstance(v, str) or v == k:
            continue
        new_v = v
        for pat, repl in compiled:
            new_v = pat.sub(repl, new_v) if args.regex else new_v.replace(pat, repl)
        if new_v != v:
            data[k] = new_v
            changed += 1

    out_path = args.output or args.input
    atomic_save_json(data, out_path, backup=(out_path == args.input))
    print(f"[替换完成] 共修改 {changed:,} 条译文 -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MTool 质检与反思精修工具 v2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="扫描翻译 JSON 并导出问题清单")
    p_audit.add_argument("input", type=Path)
    p_audit.add_argument("-o", "--output", type=Path, default=Path("issues.json"))
    p_audit.add_argument("--glossary", type=Path, default=None)
    p_audit.add_argument("--max-line-len", type=int, default=0)
    p_audit.add_argument("--ignore-untranslated", action="store_true")

    p_ext = sub.add_parser("extract", help="按条件抽取子集为 TSV(人修) 或 JSON(API 精修)")
    p_ext.add_argument("input", type=Path)
    p_ext.add_argument("-o", "--output", type=Path, required=True)
    p_ext.add_argument("--src-regex", default="")
    p_ext.add_argument("--dst-regex", default="")
    p_ext.add_argument("--min-len", type=int, default=0)
    p_ext.add_argument("--limit", type=int, default=0)

    p_fix = sub.add_parser("fix", help="调用大参数模型对问题清单进行反思精修")
    p_fix.add_argument("issues", type=Path)
    p_fix.add_argument("-o", "--output", type=Path, default=Path("refined_patch.json"))
    p_fix.add_argument("-c", "--config", type=Path, default=Path("config.json"))
    p_fix.add_argument("--provider", default=None, help="临时覆盖精修 provider (如 relay / deepseek)")
    p_fix.add_argument("--glossary", type=Path, default=None)
    p_fix.add_argument("--bible", type=Path, default=None)
    p_fix.add_argument("--style", default="")

    p_merge = sub.add_parser("merge", help="将精修补丁 JSON 或人工改完的 TSV 合并回主文件")
    p_merge.add_argument("main", type=Path)
    p_merge.add_argument("patch", type=Path)
    p_merge.add_argument("-o", "--output", type=Path, default=None)

    p_rep = sub.add_parser("replace", help="按规则文件全局批量硬替换译文")
    p_rep.add_argument("input", type=Path)
    p_rep.add_argument("rules", type=Path)
    p_rep.add_argument("-o", "--output", type=Path, default=None)
    p_rep.add_argument("--regex", action="store_true")

    args = parser.parse_args()
    if args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "fix":
        asyncio.run(run_fix(args))
    elif args.cmd == "merge":
        cmd_merge(args)
    elif args.cmd == "replace":
        cmd_replace(args)


if __name__ == "__main__":
    main()
