"""Optional paid DeepSeek benchmark. Uses only synthetic fixtures, not local game data.
Run once per checkout via python tools/benchmark.py PATH --live --output OUT.json
Without --live, show fixture counts and make no network calls.
--check-edit adds a paid translation after changing terminology in-memory.
--summary-only replaces OCR/translation by the synthetic answers recorded once.
The full comparison contains three reads, three translations and one
manual summary. Additional calls are labelled separately.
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
    seed(ctx)
    frames = [] if options.summary_only else [jpeg(text) for text in SAMPLES]
    result = {
        "memory_chars": len(ctx.summary), "history_count": len(ctx.history),
        "model": cfg.translator_model, "summary_target": cfg.summary_max_tokens,
        "eligible": ctx.prepare_summarization().count, "calls": [], "translations": [],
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

    def persist():
        options.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")

    async def measured(**kwargs):
        if len(result["calls"]) >= 8:
            raise RuntimeError("run budget exceeded")
        start = time.perf_counter()
        response = await create(**kwargs)
        usage = response.usage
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
            for expected, frame in zip(SAMPLES, frames):
                role = "ocr"
                jp, scene = await tr.read_screen(base64.b64encode(frame).decode("ascii"))
                ctx.current_scene_description = scene
                role = "translation"
                zh = await tr.translate(jp)
                result["translations"].append({"expected": expected, "jp": jp, "zh": zh, "scene": scene})
                persist()
            role = "summary"
            result["summary_count"] = ctx.prepare_summarization().count
            result["summary_committed"] = await tr._summarize_context()
            result["summary_chars"] = len(ctx.summary)
            result["summary"] = ctx.summary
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
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-edit", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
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
