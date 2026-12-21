"""Optional paid DeepSeek benchmark. Uses only synthetic fixtures, not local game data.
Run once per checkout via python tools/benchmark.py PATH --live --output OUT.json
Without --live, show fixture counts and make no network calls.
--check-edit adds a paid translation after changing terminology in-memory.
--summary-only replaces OCR/translation by the synthetic answers recorded once.
--summary-pair forces two successive summaries of the same synthetic trace.
Use --manual smart to exercise the combined path, --screens-only to skip
summarization, or --matrix for a synthetic 13-page UI stress test.
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import time
import unicodedata
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

SAMPLES = (
    "ミオ：星の栞を東の書庫に返して。",
    "レン：今すぐ？",
    "ミオ：ううん、明日の朝でいいよ。",
)
TERMS = "星の栞 → 星笺\n東の書庫 → 东藏书室"


def jpeg(text):
    # Typography-only slide in a game-like lower-third layout.
    frame = Image.new("RGB", (1280, 720), "#21394a")
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((58, 516, 1222, 672), radius=20, fill="#102331", outline="#97b7c7", width=2)
    font = ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/meiryo.ttc"), 43)
    draw.text((100, 546), text, font=font, fill="#ffffff")
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG", quality=91)
    return buffer.getvalue()


MATRIX = (
    ("宮野「鍵は図書室に返したの？」", 0),
    ("鈴木「ううん、まだだよ。」", 0),
    ("図書室へ向かう\nここでもう少し待つ\n教室を出る", 0),
    ("", 0),
    ("レン：この本、もう読んだ？", 1),
    ("ミオ：ううん、まだ読んでない。", 1),
    ("ミオ：じゃ、先に返しに行ってくれる？", 1),
    ("レン：東の書庫にある青い箱だよね。", 1),
    ("ミオ：星の栞は手元に残しておいてね。", 1),
    ("マスター、ここを離れてはいけません。", 2),
    ("端末の番号は０８３１、忘れないで。", 2),
    ("マスター、もう少しお待ちください。", 2),
    ("扉を開ける\n引き返す", 2),
)

# The same speaker over several pages, a moving page indicator, two
# different backdrops, a speaker change, and a menu. All dialogue is invented.
DIALOGUE = (
    ("ミオ\n今日は図書室で待っていて。\n本が届いたらすぐに知らせるよ。", 0),
    ("ミオ\n鍵はもう返したから、\n先生に借りてね。", 0),
    ("レン\n本はどこに置けばいいの？", 0),
    ("レン\nこの机の上でいいかな？", 0),
    ("レン\n外はもう暗くなったね。", 1),
    ("レン\nまだ誰も来ていないよ。", 1),
    ("ミオ\nそろそろ帰ろうか。", 1),
    ("ミオ\n明日の朝、また会おう。", 1),
    ("駅まで歩く\n図書室に戻る", 1),
    ("ミオ\n忘れ物はない？", 0),
    ("ミオ\nこの青い鍵は君のだよね。", 0),
    ("ミオ\nなくさないように気をつけて。", 0),
)


def dialogue_frame(text, style, index):
    frame = Image.new("RGB", (1280, 720), ("#8ac1db", "#11213e")[style])
    draw = ImageDraw.Draw(frame)
    draw.ellipse((200, 90, 328, 218), fill=("#ffdc44", "#fff5db")[style])
    draw.rectangle((0, 470, 1279, 719), fill="#123661")
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/meiryo.ttc"
    for row, line in enumerate(text.splitlines()):
        draw.text((116, 483 + row * 65), line, font=ImageFont.truetype(str(path), 30 if not row else 35),
                  fill="white", anchor="lt")
    dy = 5 * (index % 2)
    draw.polygon([(1170, 658 + dy), (1190, 658 + dy), (1180, 668 + dy)], fill="#eef9ff")
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG", quality=95, subsampling=0)
    return buffer.getvalue()


def matrix_frame(text, style):
    size = [(320, 240), (1280, 720), (960, 540)][style]
    top = [148, 516, 349][style]
    px = [14, 36, 28][style]
    frame = Image.new("RGB", size, ("#302c37", "#17294a", "#302f21")[style])
    draw = ImageDraw.Draw(frame)
    for j in range(5):
        x = 20 + int(size[0] * .2) * j
        draw.rectangle((x, 40, x + int(size[0] * .1), top - 50), fill="#657281")
    draw.rectangle((0, top, size[0] - 1, size[1] - 5), fill="#0d1729", outline="#8991b9")
    if text:
        font = ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/meiryo.ttc"), px)
        draw.multiline_text((size[0] // 16, top + px // 2), text, font=font, fill="#f6f6f6",
                            spacing=5, stroke_width=int(bool(style)), stroke_fill="#08090a")
    if not style:
        frame = frame.resize((640, 480), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG", quality=95, subsampling=0)
    return buffer.getvalue()


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def seed(ctx):
    # Large legacy summary with redundant facts, modelling old compaction drift.
    facts = [
        f"第{i}号书架由レン整理。ミオ曾负责{(i % 9) + 1}楼的书籍归还，两人互相直呼其名。未确认当天的值班安排。"
        for i in range(1, 113)
    ]
    days = [
        f"第{i}天在书库查阅第{i + 20}册借阅记录。レン发现一张蓝色书签，未能判断是谁留下的。管理员正在点算馆藏。"
        for i in range(1, 76)
    ]
    ctx.summary = (
        "1. 人物\nミオ是图书管理员。レン是新来的助手。\n" + "\n".join(facts)
        + "\n2. 当前情境\n两人正在商议还书，下次离开图书馆的时间尚未确定。\n"
        + "3. 已读剧情\n" + "\n".join(days)
        + "\n4. 术语与译法\n星の栞 曾被误译为星之书签，旧译文待修正。"
    )
    for i in range(1, 43):
        ctx.current_scene_description = f"画面中是图书馆，木制书架旁有一张桌子，上面放着第{i}册登记簿。"
        ctx.add_line(f"レン：第{i}巻の記録も、今日中に調べたほうがいいかな。", f"レン：第{i}卷的记录也最好今天查一下吧。")


async def benchmark(options):
    import config
    from context_manager import ContextManager
    from translator import Translator

    cfg = config.Config(game_title="星明かりの図書館（架空テスト）", game_notes="仅游戏人物姓名保留日文，不要自行补全说话人。")
    if hasattr(cfg, "glossary"):
        cfg.glossary = TERMS
    else:
        cfg.game_notes += "\n固定译法：\n" + TERMS
    ctx = ContextManager(cfg.context_summarize_tokens, cfg.context_min_recent_lines)
    if options.summary_pair:
        # Two 24-line chapters and a protected tail. Distinctive facts in
        # each chapter test preservation of earlier clues and uncertainty.
        for n in range(54):
            if n == 0:
                jp, zh = "ミオ：青い鍵の持ち主はまだ分からない。", "ミオ：蓝钥匙的主人还不清楚。"
            elif n == 24:
                jp, zh = "レン：貸出番号は０８３１。まだ返していない。", "レン：借阅编号是0831。还没有归还。"
            else:
                jp = f"レン：第{n}巻の記録も調べようか。"
                zh = f"レン：要不要也查查第{n}卷的记录？"
            ctx.current_scene_description = "图书馆，桌上摊着一本登记簿。"
            ctx.add_line(jp, zh)
        samples, frames = [], []
    elif options.dialogue:
        seed(ctx)
        samples = [text for text, _ in DIALOGUE]
        frames = [dialogue_frame(*row, index) for index, row in enumerate(DIALOGUE)]
    elif options.matrix:
        cfg.game_title = "月色図書館（架空）"
        cfg.game_notes = "游戏角色名保留日语，现实人物按通用译名。"
        cfg.glossary = "マスター→御主\n星の栞→星笺\n東の書庫→东藏书室"
        samples = [text for text, _ in MATRIX]
        frames = [matrix_frame(*row) for row in MATRIX]
    else:
        seed(ctx)
        samples = SAMPLES
        frames = [] if options.summary_only else [jpeg(text) for text in samples]
    result = {
        "memory_chars": len(ctx.summary or ""), "history_count": len(ctx.history),
        "model": cfg.translator_model, "summary_target": cfg.summary_max_tokens,
        "eligible": getattr(ctx.prepare_summarization(), "count", 0), "calls": [], "translations": [],
        "frame_sha256": [hashlib.sha256(frame).hexdigest() for frame in frames]
    }
    if not options.live:
        print(json.dumps(result, ensure_ascii=False))
        return
    if not options.output or options.output.exists():
        raise SystemExit("For a live run, specify a fresh --output file.")
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key and Path(config.CONFIG_PATH).is_file():
        key = json.loads(Path(config.CONFIG_PATH).read_text(encoding="utf-8-sig")).get("deepseek_api_key")
    if not key:
        raise SystemExit("No DeepSeek key configured.")
    cfg.deepseek_api_key = key
    tr = Translator(cfg, ctx)
    tr._log_call = lambda *a, **kw: None
    client = tr._clients["deepseek"]
    create = client.chat.completions.create
    role = None
    manual = None
    if options.manual:
        from local_ocr import MeikiReader
        from manual_reader import ManualReader, inspect_frame
        local = MeikiReader()
        cfg.manual_reader = options.manual
        if options.prewarm and hasattr(local, "warm_cached"):
            start = time.perf_counter()
            result["warmed"] = await asyncio.to_thread(local.warm_cached)
            result["warmup_seconds"] = round(time.perf_counter() - start, 3)

        async def inspect(jpeg, previous):
            return await asyncio.to_thread(inspect_frame, local, jpeg, previous)

        manual = ManualReader(cfg, ctx, tr, inspect)
        result["manual"] = options.manual
        call = tr._call

        async def with_role(*args, **kwargs):
            nonlocal role
            role = kwargs.get("role", "translation")
            return await call(*args, **kwargs)
        tr._call = with_role

    def persist():
        options.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")

    async def measured(**kwargs):
        if len(result["calls"]) >= (20 if options.matrix or options.dialogue else 8):
            raise RuntimeError("run budget exceeded")
        start = time.perf_counter()
        response = await create(**kwargs)
        usage = response.usage
        if options.summary_pair:
            result.setdefault("summary_responses", []).append(response.choices[0].message.content)
            result.setdefault("formats", []).append(kwargs.get("response_format"))
        counters = {name: getattr(usage, name, None) for name in
                    ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}
        counters.update(role=role, elapsed=round(time.perf_counter() - start, 3), finish=response.choices[0].finish_reason)
        result["calls"].append(counters)
        persist()
        print(json.dumps(counters), flush=True)
        return response

    try:
        with patch.object(client.chat.completions, "create", measured):
            if options.summary_only:
                scenes = ("深蓝色纯色背景，画面下方有对话框，没有可见人物。",
                          "深蓝色纯色背景，下方有对话框，画面中没有可见人物。",
                          "深蓝色纯色背景，画面下方有对话框，没有可见人物。")
                answers = ("ミオ：把星笺送回东藏书室。", "レン：现在就去吗？", "ミオ：不用，明天早上就行。")
                for jp, zh, scene in zip(SAMPLES, answers, scenes):
                    ctx.current_scene_description = scene
                    ctx.add_line(jp, zh)
            for expected, frame in zip(samples, frames):
                started = time.perf_counter()
                call_index = len(result["calls"])
                role = "ocr"
                encoded = base64.b64encode(frame).decode("ascii")
                if manual:
                    jp, scene, zh = await manual.read(encoded, lambda: True)
                else:
                    jp, scene = await tr.read_screen(encoded)
                    zh = None
                ctx.current_scene_description = scene
                if zh and jp:
                    ctx.commit_manual(jp, zh, scene)
                elif jp:
                    role = "translation"
                    zh = await tr.translate(jp)
                result["translations"].append({"expected": expected, "jp": jp, "zh": zh, "scene": scene,
                                               "elapsed": round(time.perf_counter() - started, 3),
                                               "roles": [c["role"] for c in result["calls"][call_index:]],
                                               "exact": normalize(expected) == normalize(jp)})
                persist()
            if options.screens_only:
                result["app_totals"] = str(getattr(tr, "usage", None))
                persist()
                return
            role = "summary"
            result["summary_count"] = ctx.prepare_summarization().count
            result["summary_committed"] = await tr._summarize_context()
            result["summary_chars"] = len(ctx.summary)
            result["summary"] = ctx.summary
            if options.summary_pair and result["summary_committed"]:
                for i in range(24):
                    ctx.add_line(f"ミオ：第{i + 60}巻もあるよ。", f"ミオ：还有第{i + 60}卷。")
                result["second_count"] = ctx.prepare_summarization().count
                result["second_committed"] = await tr._summarize_context()
                result["second_summary"] = ctx.summary
            result["history_after"] = len(ctx.history)
            result["app_totals"] = str(getattr(tr, "usage", None))
            if options.check_edit and hasattr(cfg, "glossary"):
                role = "term_change"
                cfg.glossary = "星の栞 → 星之书签\n東の書庫 → 东侧书库"
                result["edited_answer"] = await tr.translate(SAMPLES[0])
            persist()
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--prewarm", action="store_true",
                        help="Load cached OCR before the first page, as with a bound manual window.")
    parser.add_argument("--manual", choices=("smart", "vision"),
                        help="Run the production combined screen path on a supporting checkout.")
    parser.add_argument("--screens-only", action="store_true", help="Skip paid summarization.")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-edit", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    mode.add_argument("--summary-pair", action="store_true", help="Force two summaries, no screenshots.")
    mode.add_argument("--matrix", action="store_true", help="Run 13 synthetic pages, no summary. Up to 20 calls.")
    mode.add_argument("--dialogue", action="store_true",
                      help="Run 12 synthetic pages with a moving cursor and scene changes. Up to 20 calls.")
    options = parser.parse_args()
    if options.matrix or options.dialogue:
        options.screens_only = True
        options.manual = options.manual or "smart"
    if not all((options.checkout / f).is_file() for f in ("translator.py", "config.py", "context_manager.py")):
        parser.error("Specify the root of a trusted VNTL checkout.")
    sys.path.insert(0, str(options.checkout.resolve()))
    sys.dont_write_bytecode = True
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(benchmark(options))
    except Exception as exc:
        print("Failed", type(exc).__name__, getattr(exc, "status_code", None))
        sys.exit(1)
