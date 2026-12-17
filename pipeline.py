#!/usr/bin/env python3
"""
MTool LLM Pipeline · 多模型路由翻译精修流水线 v2
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_step(title: str, cmd: List[str]) -> None:
    print("\n" + "=" * 76)
    print(f"▶ {title}")
    print("=" * 76)
    t0 = time.monotonic()
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise SystemExit(
            f"\n[错误] 步骤失败（退出码 {res.returncode}）: {title}\n"
            "提示：进度已实时保存在断点日志中，修正配置/网络后直接重跑即可无损续传。"
        )
    print(f"✔ {title} 完成（耗时 {time.monotonic() - t0:.1f}s）")


def count_json_keys(path: Path) -> int:
    if not path.exists():
        return 0
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return 0
    obj = json.loads(raw)
    return len(obj) if isinstance(obj, dict) else 0


def check_api_keys(cfg: Dict[str, Any], used_providers: List[str]) -> None:
    missing = []
    for p in used_providers:
        spec = cfg["providers"].get(p)
        if not spec:
            raise SystemExit(f"[配置错误] providers 中未定义: {p}")
        key = str(spec.get("api_key", "")).strip()
        if p != "index_free" and (not key or key.startswith("YOUR_") or key == "sk-xxxx"):
            missing.append((p, spec.get("base_url")))
    if missing:
        lines = [f"  - [{p}] ({url})" for p, url in missing]
        raise SystemExit(
            "[配置提醒] 检测到以下后端尚未填写有效 api_key，请先编辑 config.json：\n"
            + "\n".join(lines)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="MTool 多模型路由翻译与精修流水线 v2")
    parser.add_argument("input", type=Path, help="MTool 导出的原始 JSON 文件")
    parser.add_argument("-c", "--config", type=Path, default=BASE_DIR / "config.json", help="配置文件路径")
    parser.add_argument("-o", "--output", type=Path, default=None, help="最终成品 JSON 输出路径")
    parser.add_argument("--work-dir", type=Path, default=None, help="中间文件与断点目录")
    parser.add_argument("--from-step", type=int, choices=[1, 2, 3, 4], default=1, help="从指定步骤续跑")
    parser.add_argument("--story-provider", default=None, help="临时覆盖主力翻译后端 (如 deepseek / relay)")
    parser.add_argument("--short-provider", default=None, help="临时覆盖轻量桶后端")
    parser.add_argument("--refine-provider", default=None, help="临时覆盖精修后端 (如 relay / deepseek)")
    parser.add_argument("--skip-worldbuild", action="store_true", help="跳过 Step 1 术语与角色卡建档")
    parser.add_argument("--skip-refine", action="store_true", help="跳过 Step 3-4 质检与精修")
    parser.add_argument("--pause-after-worldbuild", action="store_true", help="Step 1 后暂停核对术语表与角色卡")
    parser.add_argument("--no-pause", action="store_true", help="覆盖配置强制不暂停，全程全自动运行")
    parser.add_argument("--dry-run", action="store_true", help="仅预览过滤统计与高频说话人（0 请求）")

    args = parser.parse_args()
    input_path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"[错误] 找不到输入文件: {input_path}")

    cfg_path = args.config.resolve()
    cfg = load_config(cfg_path)
    wb_cfg = cfg["worldbuild"]
    t_cfg = cfg["translate"]
    r_cfg = cfg["refine"]

    wb_prov = wb_cfg.get("provider", "deepseek")
    story_prov = args.story_provider or t_cfg["story_provider"]
    short_prov = args.short_provider or t_cfg.get("short_provider", story_prov)
    fallback_prov = t_cfg.get("fallback_provider") or ""
    refine_prov = args.refine_provider or r_cfg["provider"]

    work_dir = (args.work_dir or (BASE_DIR / "workspace" / input_path.stem)).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    glossary_txt = work_dir / "glossary.txt"
    glossary_tsv = work_dir / "glossary_review.tsv"
    bible_md = work_dir / "character_bible.md"
    draft_zh_json = work_dir / f"{input_path.stem}_draft_zh.json"
    issues_json = work_dir / "issues.json"
    patch_json = work_dir / "refined_patch.json"
    final_output = (args.output or input_path.with_name(f"{input_path.stem}_final_zh.json")).resolve()

    skip_file_str = str(t_cfg.get("skip_file", "")).strip()
    skip_file = Path(skip_file_str) if skip_file_str else None
    if skip_file and not skip_file.is_absolute():
        skip_file = BASE_DIR / skip_file

    py = sys.executable

    print("=" * 76)
    print(" MTool LLM Pipeline · 多模型路由翻译精修流水线 v2")
    print(f" 输入文件   : {input_path}")
    print(f" 工作目录   : {work_dir}")
    print(f" 最终输出   : {final_output}")
    print(f" 路由方案   : 建档=[{wb_prov}] | 主力=[{story_prov}] | 精修=[{refine_prov}] | 兜底=[{fallback_prov or '无'}]")
    print("=" * 76)

    if args.dry_run:
        cmd_wb_dry = [
            py, str(BASE_DIR / "mtool_worldbuild.py"), str(input_path),
            "-c", str(cfg_path),
            "--glossary", str(glossary_txt),
            "--tsv", str(glossary_tsv),
            "--bible", str(bible_md),
            "--no-llm",
        ]
        if skip_file and skip_file.exists():
            cmd_wb_dry.extend(["--skip-file", str(skip_file)])
        run_step("Dry-Run 1/2: 提取高频术语与主要说话人（0 请求）", cmd_wb_dry)
        cmd_dry = [
            py, str(BASE_DIR / "mtool_translate_v2.py"), str(input_path),
            "-o", str(draft_zh_json),
            "-c", str(cfg_path),
            "--story-provider", story_prov,
            "--short-provider", short_prov,
            "--dry-run",
        ]
        if skip_file and skip_file.exists():
            cmd_dry.extend(["--skip-file", str(skip_file)])
        run_step("Dry-Run 2/2: 系统 UI 过滤与通道统计预览（0 请求）", cmd_dry)
        print(f"\n预览完成！可先查看高频词候选表: {glossary_tsv}")
        return

    used_provs = []
    use_wb = wb_cfg.get("enabled", True) and not args.skip_worldbuild
    do_refine = r_cfg.get("enabled", True) and not args.skip_refine
    if use_wb and args.from_step <= 1:
        used_provs.append(wb_prov)
    if args.from_step <= 2:
        used_provs.append(story_prov)
        if t_cfg.get("enable_dual_bucket", False):
            used_provs.append(short_prov)
        if fallback_prov:
            used_provs.append(fallback_prov)
    if do_refine and args.from_step <= 4:
        used_provs.append(refine_prov)
        if fallback_prov:
            used_provs.append(fallback_prov)
    check_api_keys(cfg, list(dict.fromkeys(used_provs)))

    if use_wb and args.from_step <= 1:
        cmd_wb = [
            py, str(BASE_DIR / "mtool_worldbuild.py"), str(input_path),
            "-c", str(cfg_path),
            "--provider", wb_prov,
            "--glossary", str(glossary_txt),
            "--tsv", str(glossary_tsv),
            "--bible", str(bible_md),
        ]
        if skip_file and skip_file.exists():
            cmd_wb.extend(["--skip-file", str(skip_file)])
        run_step(f"Step 1/4: 术语表 & 角色口癖/称呼设定卡建档 [{wb_prov}]", cmd_wb)
        should_pause = (args.pause_after_worldbuild or wb_cfg.get("pause_for_review", True)) and not args.no_pause
        if should_pause:
            print("\n" + "-" * 76)
            print("[人工核对暂停] 建议花 1~2 分钟确认角色译名、昵称与对主角称呼（前辈/学长/哥哥等）：")
            print(f"  1) 术语表(直接生效) : {glossary_txt}")
            print(f"  2) 角色设定卡       : {bible_md}")
            print(f"  3) 带例句参考表     : {glossary_tsv}")
            print("改完保存后按回车继续全量翻译（Ctrl+C 退出，稍后可 --from-step 2 续跑）...")
            print("-" * 76)
            input()

    if args.from_step <= 2:
        cmd_t = [
            py, str(BASE_DIR / "mtool_translate_v2.py"), str(input_path),
            "-o", str(draft_zh_json),
            "-c", str(cfg_path),
            "--story-provider", story_prov,
            "--short-provider", short_prov,
        ]
        if glossary_txt.exists() and use_wb:
            cmd_t.extend(["--glossary", str(glossary_txt)])
        if bible_md.exists() and use_wb:
            cmd_t.extend(["--bible", str(bible_md)])
        if skip_file and skip_file.exists():
            cmd_t.extend(["--skip-file", str(skip_file)])
        run_step(f"Step 2/4: 异步全量翻译（冻结角色卡+术语缓存，主力=[{story_prov}]）", cmd_t)

    if not draft_zh_json.exists():
        raise SystemExit(f"[错误] 未找到初翻文件: {draft_zh_json}")

    if not do_refine:
        shutil.copy2(draft_zh_json, final_output)
        print(f"\n[全部完成] 已跳过精修，最终译文: {final_output}")
        return

    if args.from_step <= 3:
        cmd_a = [
            py, str(BASE_DIR / "mtool_refine_v2.py"), "audit", str(draft_zh_json),
            "-o", str(issues_json),
            "--max-line-len", str(r_cfg.get("max_line_len", 0)),
        ]
        if glossary_txt.exists() and use_wb:
            cmd_a.extend(["--glossary", str(glossary_txt)])
        run_step("Step 3/4: 全量质检（假名残留 / 控制符 / 拒答 / 术语一致 / 幻觉）", cmd_a)

    issue_cnt = count_json_keys(issues_json)
    if issue_cnt == 0:
        shutil.copy2(draft_zh_json, final_output)
        print(f"\n[全部完成] 质检 0 异常！最终译文已直接输出: {final_output}")
        return

    if args.from_step <= 4:
        cmd_f = [
            py, str(BASE_DIR / "mtool_refine_v2.py"), "fix", str(issues_json),
            "-o", str(patch_json),
            "-c", str(cfg_path),
            "--provider", refine_prov,
        ]
        if glossary_txt.exists() and use_wb:
            cmd_f.extend(["--glossary", str(glossary_txt)])
        if bible_md.exists() and use_wb:
            cmd_f.extend(["--bible", str(bible_md)])
        run_step(f"Step 4a/4: 调用 [{refine_prov}] 反思精修 {issue_cnt:,} 条问题译文", cmd_f)

        run_step(
            "Step 4b/4: 无损合并精修补丁并导出最终成品",
            [
                py, str(BASE_DIR / "mtool_refine_v2.py"), "merge",
                str(draft_zh_json), str(patch_json),
                "-o", str(final_output),
            ],
        )

    print("\n" + "=" * 76)
    print(" 全部流水线完成！")
    print(f" 最终可导入 MTool 的译文 : {final_output}")
    print(f" 术语表/角色卡/断点目录  : {work_dir}")
    print("=" * 76)


if __name__ == "__main__":
    main()
