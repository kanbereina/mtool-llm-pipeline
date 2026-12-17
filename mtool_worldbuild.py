#!/usr/bin/env python3
"""
Step 1: MTool 术语表 + 角色口癖与称呼关系设定卡 (Character Bible) 生成器
- 全面去除奇幻/RPG硬编码，完全由 config.json 的 game_context 与 term_categories 动态驱动
- 针对现代日常剧情与角色模拟：重点提取说话人、相互称呼、地点/店铺/学校/社团与日常高频专词
"""

import argparse
import asyncio
import csv
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from llm_router import (
    LLMRouter,
    extract_json_dict,
    fast_dumps,
    fast_loads,
    load_config_json,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


RE_CONTROL = re.compile(
    r"(?:\\[A-Za-z]+\[\d*\]|\\[A-Za-z]+<[^>]*>|\\[\.\|\!\>\<\^\$\\\{\}]|<[^<>]{1,50}>|%\d+|%[sdif]|\{[\w\d_:-]{0,30}\})"
)
RE_NON_TEXT = re.compile(
    r"(?i)(?:\.(?:png|jpe?g|webp|ogg|m4a|wav|mp3|json|js|rpgmvo|rpgmvp|ttf|otf)$)"
    r"|^(?:https?://|data/|img/|audio/|js/|\$game|\$data|this\.|SceneManager|AudioManager|EV\d+|MAP\d+)"
)
RE_SENTENCE_PUNCT = re.compile(r"[。！？!?、，,\n\r「」『』【】（）()《》\[\]…—~～♡♥♪\s]")
RE_HAS_KANJI_OR_KATA = re.compile(r"[\u30A1-\u30FA\u4E00-\u9FFF]")

RE_SPEAKER_BRACKET = re.compile(r"^\s*【([^\s【】「」『』、。！？\n\r]{1,10})】\s*(?:\n\s*)?([「『].+)", re.S)
RE_SPEAKER_COLON = re.compile(r"^\s*([^\s【】「」『』、。！？…・：:\n\r]{1,10})\s*[：:]\s*([「『].+)", re.S)
RE_SPEAKER_NEWLINE = re.compile(r"^\s*([^\s【】「」『』、。！？…・\n\r]{1,10})\n\s*([「『].+)", re.S)

# 兼容现代日常与职场/校园称呼后缀（さん/くん/ちゃん/先輩/先生/店長/部長/社長/様 等）
RE_HONORIFIC = re.compile(
    r"(?<![ァ-ヶーヴ一-龥々])([ァ-ヶーヴ]{2,10}|[一-龥々]{1,5})"
    r"(?:さん|くん|ちゃん|様|さま|先輩|先生|店長|部長|社長|課長|会長|兄さん|姉さん|お兄ちゃん|お姉ちゃん|博士|師匠)(?![ァ-ヶー一-龥々])"
)
RE_KATAKANA = re.compile(r"[ァ-ヶーヴ]{2,14}(?:・[ァ-ヶーヴ]{2,10})?")
RE_EMPHASIS = re.compile(r"[『《]([^『』《》\n\r。！？]{2,12})[』》]")
RE_KANJI_CHUNK = re.compile(r"[一-龥々ヶ]{2,8}")
RE_NO_COMPOUND = re.compile(r"[一-龥々ァ-ヶー]{1,4}の[一-龥々ァ-ヶー]{1,4}")
RE_ONOMATOPOEIA = re.compile(r"^(?:(.{1,3})\1+|ー+|[ア-オァ-ォハ-ホ]+ッ?)$")

STOPWORDS: Set[str] = {
    "アイテム", "スキル", "ステータス", "メニュー", "セーブ", "ロード", "ゲーム", "システム",
    "ダメージ", "レベル", "ポイント", "ゴールド", "イベント", "クエスト", "パーティ", "パーティー",
    "マップ", "ショップ", "クリア", "コンフィグ", "ボリューム", "タイトル", "ボタン", "クリック",
    "スタート", "リセット", "キャンセル", "メッセージ", "ウィンドウ", "テキスト", "ページ", "リスト",
    "データ", "ファイル", "キャラ", "キャラクター", "プレイヤー", "オプション", "チュートリアル",
    "エンディング", "ストーリー", "シナリオ", "エピソード", "シーン", "ステージ", "エリア", "フロア",
    "ルート", "ノーマル", "ハード", "イージー", "ランダム", "ボーナス", "パターン", "タイミング",
    "バランス", "イメージ", "タイプ", "クラス", "ランク", "ターゲット", "ターン", "チェック", "セット",
    "モード", "オン", "オフ", "マックス", "ゼロ", "プラス", "マイナス", "アップ", "ダウン",
    "スピード", "パワー", "チャプター", "プロフィール", "ギャラリー", "ヘルプ", "スケジュール",
    "カレンダー", "メッセージ", "スマホ", "パソコン", "テレビ", "ラジオ", "メール", "ネット",
    "ニュース", "ドラマ", "ドア", "ベッド", "テーブル", "イス", "トイレ", "シャワー", "タオル",
    "パン", "コーヒー", "ミルク", "ワイン", "ビール", "スープ", "サラダ", "ケーキ", "ジュース",
    "ドレス", "シャツ", "スカート", "パンツ", "ブーツ", "コート", "リボン", "リング", "ネックレス",
    "カメラ", "テスト", "ダミー", "デバッグ", "プラグイン", "フォント", "メイリオ", "ゴシック",
    "お兄", "お姉", "お母", "お父", "おじ", "おば", "お客", "お嬢", "お子", "お前", "お宅",
    "お医者", "お巡り", "お隣", "お相手", "奥", "旦那", "ご主人", "皆", "自分", "相手",
    "人間", "子供", "大人", "男", "女", "少女", "少年", "青年", "老人", "仲間", "友達", "友人",
    "誰", "何者", "本人", "全員", "一人", "二人", "三人", "他人", "世界", "場所", "時間",
    "今日", "明日", "昨日", "毎日", "最近", "最初", "最後", "全部", "一緒", "本当", "大丈夫",
    "必要", "可能", "確認", "選択", "設定", "変更", "終了", "開始", "完了", "失敗", "成功",
    "獲得", "消費", "使用", "入手", "発生", "移動", "会話", "好感度", "体力", "所持金",
    "状態", "効果", "名前", "意味", "理由", "方法", "気持ち", "言葉", "約束", "秘密", "記憶",
    "準備", "注意", "危険", "安全", "発見", "調査", "報告", "依頼", "記録", "情報", "説明",
    "詳細", "戻る", "進む", "閉じる", "開く", "決定", "中止", "はい", "いいえ",
    "？？？", "???", "ナレーション", "システム", "店員", "通行人", "男", "女", "男性", "女性",
    "客", "先生", "先輩", "同僚", "上司", "生徒", "学生", "俺", "僕", "私", "彼", "彼女", "母", "父", "兄", "姉", "弟", "妹", "声", "主",
}

DEFAULT_CATEGORIES = ["人名", "称呼", "地点", "机构", "物品", "活动", "术语"]


@dataclass
class TermCandidate:
    term: str
    total_count: int = 0
    tags: Counter = field(default_factory=Counter)
    examples: List[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return (
            self.tags["speaker"] * 6.0
            + self.tags["honorific"] * 4.5
            + self.tags["db_term"] * 3.0
            + self.tags["emphasis"] * 2.5
            + self.tags["katakana"] * 1.0
        )

    @property
    def primary_source(self) -> str:
        return self.tags.most_common(1)[0][0] if self.tags else "unknown"


def clean_text(text: str) -> str:
    return RE_CONTROL.sub("", text).strip()


def normalize_term(term: str) -> str:
    return term.strip(" ・ー-_=：:「」『』【】()（）[]《》♡♥♪")


def is_valid_candidate(term: str, allow_single: bool = False) -> bool:
    min_len = 1 if allow_single else 2
    if not term or len(term) < min_len or len(term) > 14:
        return False
    if term in STOPWORDS:
        return False
    if RE_SENTENCE_PUNCT.search(term):
        return False
    if RE_ONOMATOPOEIA.match(term):
        return False
    if not RE_HAS_KANJI_OR_KATA.search(term):
        return False
    if re.search(r"[0-9A-Za-z_/\\]", term):
        return False
    return True


def add_example(cand: TermCandidate, sentence: str, max_examples: int = 2) -> None:
    if len(cand.examples) >= max_examples:
        return
    compact = re.sub(r"\s+", " ", sentence).strip()
    if len(compact) < 6:
        return
    if len(compact) > 75:
        idx = compact.find(cand.term)
        start = max(0, idx - 25) if idx != -1 else 0
        compact = compact[start : start + 75]
    if compact not in cand.examples:
        cand.examples.append(compact)


def extract_terms_and_speakers(
    data: Dict[str, str],
    min_freq: int = 3,
    top_terms: int = 180,
    top_speakers: int = 20,
    samples_per_speaker: int = 20,
    skip_regexes: Optional[List[re.Pattern]] = None,
) -> Tuple[List[TermCandidate], Dict[str, List[str]]]:
    cleaned_lines: List[str] = []
    standalone_terms: Set[str] = set()
    skip_pats = skip_regexes or []

    for k in data.keys():
        if not isinstance(k, str) or not k.strip():
            continue
        if RE_NON_TEXT.search(k):
            continue
        if any(p.search(k.strip()) for p in skip_pats):
            continue
        c = clean_text(k)
        if not c:
            continue
        cleaned_lines.append(c)
        if 2 <= len(c) <= 10 and not RE_SENTENCE_PUNCT.search(c) and is_valid_candidate(c):
            standalone_terms.add(c)

    candidates: Dict[str, TermCandidate] = {}
    speaker_lines: Dict[str, List[str]] = defaultdict(list)
    speaker_counts: Counter = Counter()

    def record(raw_term: str, tag: str, line: str) -> None:
        t = normalize_term(raw_term)
        if not is_valid_candidate(t, allow_single=(tag == "speaker")):
            return
        cand = candidates.get(t)
        if cand is None:
            cand = TermCandidate(term=t)
            candidates[t] = cand
        cand.total_count += 1
        cand.tags[tag] += 1
        add_example(cand, line)

    for line in cleaned_lines:
        for pat in (RE_SPEAKER_BRACKET, RE_SPEAKER_COLON, RE_SPEAKER_NEWLINE):
            m = pat.match(line)
            if m:
                spk = normalize_term(m.group(1))
                utt = re.sub(r"\s+", " ", m.group(2)).strip()
                if is_valid_candidate(spk, allow_single=True):
                    record(spk, "speaker", line)
                    speaker_counts[spk] += 1
                    if len(utt) >= 6 and len(speaker_lines[spk]) < samples_per_speaker * 3:
                        speaker_lines[spk].append(utt[:95])
                break

        for m in RE_HONORIFIC.finditer(line):
            record(m.group(1), "honorific", line)

        for m in RE_EMPHASIS.finditer(line):
            record(m.group(1), "emphasis", line)

        for m in RE_KATAKANA.finditer(line):
            w = m.group(0)
            record(w, "katakana", line)
            if w in standalone_terms and line != w:
                record(w, "db_term", line)

        if len(line) > 10:
            for m in RE_KANJI_CHUNK.finditer(line):
                w = m.group(0)
                if w in standalone_terms:
                    record(w, "db_term", line)
            for m in RE_NO_COMPOUND.finditer(line):
                w = m.group(0)
                if w in standalone_terms:
                    record(w, "db_term", line)

    filtered = [
        c for c in candidates.values()
        if c.tags["speaker"] >= 2 or c.total_count >= min_freq
    ]
    filtered.sort(key=lambda c: (-c.score, -c.total_count, -len(c.term)))

    final_terms: List[TermCandidate] = []
    kept: List[Tuple[str, int]] = []
    for cand in filtered:
        if len(final_terms) >= top_terms:
            break
        if any(cand.term != lt and cand.term in lt and cand.total_count <= lc * 1.15 for lt, lc in kept):
            continue
        final_terms.append(cand)
        kept.append((cand.term, cand.total_count))

    major_speakers: Dict[str, List[str]] = {}
    for spk, cnt in speaker_counts.most_common(top_speakers):
        if cnt < 3:
            continue
        pool = list(dict.fromkeys(speaker_lines[spk]))
        if not pool:
            continue
        if len(pool) > samples_per_speaker:
            step = len(pool) / samples_per_speaker
            pool = [pool[int(i * step)] for i in range(samples_per_speaker)]
        major_speakers[spk] = pool

    return final_terms, major_speakers


async def build_glossary_via_llm(
    router: LLMRouter,
    provider_name: str,
    candidates: List[TermCandidate],
    batch_size: int,
    game_context: str,
    categories: List[str],
) -> Dict[str, Tuple[str, str]]:
    client = router.get(provider_name)
    batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]
    results: Dict[str, Tuple[str, str]] = {}
    cat_str = "、".join(categories)

    sys_prompt = (
        f"你是资深日本游戏中文化术语统筹（当前项目题材：{game_context}）。\n"
        "请审核以下高频候选词，输出严格合法的 JSON。\n"
        "规则：\n"
        "1. 保持数字 key 不变。\n"
        f"2. 属于需要全篇统一译名的专有名词（人名、固定昵称、店铺/地名、学校/公司/社团、特色物品或系统专词）时，value 输出格式为：\"分类|中文译名\"，分类限用：{cat_str}。\n"
        "3. 普通日常日语词汇、拟声词、泛用动词/形容词、系统UI按钮或残缺片段直接输出 \"SKIP\"。\n"
        "4. 日本现代人名若原文是汉字则保留自然中文读法/字形，片假名/假名人名结合例句语气判断性别并给出自然贴合现代日常二次元审美的中文译名，不加括号注释。"
    )

    pbar = tqdm(total=len(batches), desc="Glossary", unit="batch") if tqdm else None

    async def run_one(batch: List[TermCandidate]) -> None:
        payload_obj = {
            str(i): f"{c.term} [来源:{c.primary_source}, 频次:{c.total_count}] 例句: {' / '.join(c.examples[:2])}"
            for i, c in enumerate(batch)
        }
        user_msg = "请审核以下候选词并返回 JSON：\n" + fast_dumps(payload_obj, indent=False)
        try:
            raw = await client.chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=4096,
                expect_json=True,
                check_refusal=False,
            )
            parsed = extract_json_dict(raw) or {}
            for idx, cand in enumerate(batch):
                val = str(parsed.get(str(idx), "")).strip()
                if not val or val.upper() == "SKIP":
                    continue
                if "|" in val:
                    cat, zh = val.split("|", 1)
                    cat, zh = cat.strip(), zh.strip()
                else:
                    cat, zh = "术语", val
                if zh and zh.upper() != "SKIP" and not re.search(r"[\u3041-\u3096\u30A1-\u30FA]", zh):
                    results[cand.term] = (cat or "术语", zh)
        except Exception as e:
            print(f"[警告] 术语批次异常已跳过: {e}")
        finally:
            if pbar:
                pbar.update(1)

    await asyncio.gather(*(run_one(b) for b in batches))
    if pbar:
        pbar.close()
    return results


async def build_character_bible_via_llm(
    router: LLMRouter,
    provider_name: str,
    speakers: Dict[str, List[str]],
    translated_terms: Dict[str, Tuple[str, str]],
    game_context: str,
) -> str:
    if not speakers:
        return ""
    client = router.get(provider_name)

    blocks = []
    for spk, utts in speakers.items():
        zh_hint = translated_terms.get(spk, ("", ""))[1]
        header = f"### {spk}" + (f"（建议译名：{zh_hint}）" if zh_hint else "")
        sample_lines = "\n".join(f"- {u}" for u in utts)
        blocks.append(f"{header}\n{sample_lines}")

    sys_prompt = (
        f"你是资深日本剧情与角色模拟游戏本地化总校对（当前项目题材：{game_context}）。\n"
        "请根据各主要角色的代表日文台词，整理一份极简、可直接冻结注入翻译 System Prompt 的《角色口癖与人际关系设定卡》。\n"
        "输出要求：\n"
        "1. 每位角色严格占 1 行，格式：`- 日文原名 -> 中文译名 | 性别与身份关系 | 自称与口癖风格 | 对主角的称呼与亲疏语气变化`\n"
        "2. 重点提炼：日语第一人称（私/あたし/うち/僕/俺等）、性格人设（如元气、率直、温柔、高冷、沉稳、腼腆）、敬语/平语切换规律，以及对主角的固定称呼（如前辈/学长/哥哥/直呼其名/你）。\n"
        "3. 用词简练可执行，总长度控制在 1200 字以内，不要写任何开场白或总结。"
    )
    user_msg = "以下是提取出的主要角色代表台词：\n\n" + "\n\n".join(blocks)

    raw = await client.chat(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=2048,
        expect_json=False,
        check_refusal=False,
    )
    return raw.strip()


def save_outputs(
    candidates: List[TermCandidate],
    translated: Dict[str, Tuple[str, str]],
    bible_md: str,
    glossary_path: Path,
    tsv_path: Path,
    bible_path: Path,
    categories: List[str],
) -> int:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["日文原词", "分类", "建议译名", "频次", "提取来源", "语境例句"])
        for c in candidates:
            cat, zh = translated.get(c.term, ("", ""))
            w.writerow([c.term, cat, zh, c.total_count, c.primary_source, " | ".join(c.examples[:2])])

    grouped: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for c in candidates:
        if c.term in translated:
            cat, zh = translated[c.term]
            grouped[cat].append((c.term, zh))

    ordered_cats = [c for c in categories if c in grouped] + [c for c in grouped if c not in categories]
    lines = [
        "# 自动生成的术语表（格式: 日文原文=中文译文）",
        "# 将被静态冻结写入 System Prompt 以吃满 DeepSeek / 中转站 Prompt Caching",
        "",
    ]
    count = 0
    for cat in ordered_cats:
        lines.append(f"# === {cat} ({len(grouped[cat])}) ===")
        for jp, zh in grouped[cat]:
            lines.append(f"{jp}={zh}")
            count += 1
        lines.append("")

    glossary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = glossary_path.with_suffix(glossary_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, glossary_path)

    if bible_md:
        bible_path.parent.mkdir(parents=True, exist_ok=True)
        bible_path.write_text("# 角色口癖与人际关系设定卡\n\n" + bible_md + "\n", encoding="utf-8")

    return count


async def run_worldbuild(args: argparse.Namespace) -> None:
    cfg = load_config_json(args.config)
    wb_cfg = cfg["worldbuild"]
    provider_name = args.provider or wb_cfg.get("provider", "deepseek")
    game_context = str(wb_cfg.get("game_context", "现代日本日常剧情与角色互动模拟游戏"))
    categories = list(wb_cfg.get("term_categories") or DEFAULT_CATEGORIES)

    t0 = time.monotonic()
    print(f"[建档 1/3] 扫描 MTool JSON 提取高频术语与主要说话人: {args.input} ...")
    data: Dict[str, str] = fast_loads(args.input.read_bytes())

    skip_pats: List[re.Pattern] = []
    if args.skip_file and args.skip_file.exists():
        for ln in args.skip_file.read_text(encoding="utf-8-sig").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                skip_pats.append(re.compile(ln))

    candidates, speakers = extract_terms_and_speakers(
        data,
        min_freq=int(wb_cfg.get("min_freq", 3)),
        top_terms=int(wb_cfg.get("top_terms", 180)),
        top_speakers=int(wb_cfg.get("top_speakers", 20)),
        samples_per_speaker=int(wb_cfg.get("samples_per_speaker", 20)),
        skip_regexes=skip_pats,
    )
    print(
        f"          扫描完成 ({time.monotonic() - t0:.2f}s) | "
        f"高频候选词: {len(candidates)} | 主要说话人: {len(speakers)}"
    )

    if args.no_llm:
        save_outputs(candidates, {}, "", args.glossary, args.tsv, args.bible, categories)
        print(f"[Dry-Run] 已导出候选词表至 {args.tsv}（识别出说话人: {list(speakers.keys())[:10]}）")
        return

    async with LLMRouter(cfg["providers"], active_names=[provider_name]) as router:
        print(f"[建档 2/3] 调用 [{provider_name}] 审核术语表并生成角色口癖与称呼设定卡...")
        translated = await build_glossary_via_llm(
            router=router,
            provider_name=provider_name,
            candidates=candidates,
            batch_size=int(wb_cfg.get("batch_size", 30)),
            game_context=game_context,
            categories=categories,
        )

        bible_md = ""
        if wb_cfg.get("enable_character_bible", True) and speakers:
            bible_md = await build_character_bible_via_llm(
                router=router,
                provider_name=provider_name,
                speakers=speakers,
                translated_terms=translated,
                game_context=game_context,
            )

        saved = save_outputs(candidates, translated, bible_md, args.glossary, args.tsv, args.bible, categories)
        print(f"[建档 3/3] 完成！保留有效术语 {saved} 条 | 角色设定卡: {'已生成' if bible_md else '无说话人跳过'}")
        print(f"          术语表   : {args.glossary}")
        print(f"          复核表   : {args.tsv}")
        if bible_md:
            print(f"          角色卡   : {args.bible}")
        router.print_stats()


def main() -> None:
    parser = argparse.ArgumentParser(description="MTool 术语表与角色设定卡自动建档")
    parser.add_argument("input", type=Path, help="MTool 导出的原始 JSON")
    parser.add_argument("-c", "--config", type=Path, default=Path("config.json"), help="配置文件路径")
    parser.add_argument("--provider", default=None, help="覆盖配置文件中的 worldbuild provider")
    parser.add_argument("--glossary", type=Path, default=Path("glossary.txt"), help="术语表输出路径")
    parser.add_argument("--tsv", type=Path, default=Path("glossary_review.tsv"), help="Excel 复核表输出路径")
    parser.add_argument("--bible", type=Path, default=Path("character_bible.md"), help="角色设定卡输出路径")
    parser.add_argument("--skip-file", type=Path, default=None, help="自定义跳过正则文件（同步排除开发注释与开关名）")
    parser.add_argument("--no-llm", action="store_true", help="仅做本地统计预览，不调用 API")

    args = parser.parse_args()
    asyncio.run(run_worldbuild(args))


if __name__ == "__main__":
    main()
