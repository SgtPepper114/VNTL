"""Offline paired CPU benchmark on synthetic Japanese game dialogue.

Run with the project's Python after installing the Meiki models. No images,
transcripts or API keys are read from the game. The reference keeps punctuation,
ignores whitespace and folds NFKC. Furigana is an annotation, not a second line.
These are development fixtures, not an estimate of error rates in any game.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import statistics
import sys
import time
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import local_ocr


FONTS = ("YuGothM.ttc", "meiryo.ttc", "yumin.ttf", "BIZ-UDGothicR.ttc", "YuGothB.ttc", "msmincho.ttc")
LINES = (
    ("朝霧葵", "「凛ちゃん、時計塔の鍵を持ってる？」", "帰り道、あの放送が流れ始めた。"),
    ("七瀬", "「残りは八秒だけだ。急いで！」", "取り残された三人は窓を見上げた。"),
    ("橘リョウ", "「どうして僕の番号を知ってるんだ？」", "胸の奥が、ずきずきと痛む。"),
    ("長谷川恵", "「お母さん、明日は学校が休みなの？」", "居間の明かりが、不意に消えた。"),
    ("神楽坂", "「大丈夫？　ひとりで立てるかい？」", "彼女はうなずいて鞄に手を伸ばした。"),
    ("風見", "「本当に、もう一度やり直せるのか？」", "あれ以来、列車はここに来ない。"),
)
LONG = "窓の向こうに見えたのは、誰も乗っていない真っ白な船と、夕暮れの海岸を歩いている二人の子供だけだった。"
# Original width, height, body text size in pixels.
SCENES = {
    "normal": (1280, 720, 31), "small": (1280, 720, 17), "tiny": (1920, 1080, 16),
    "lowres": (480, 270, 14), "blurry": (704, 396, 17), "name": (960, 540, 24),
    "long": (1920, 1080, 28), "ruby": (1440, 810, 36), "pale": (1024, 576, 26),
    "light": (1024, 576, 25), "busy": (1280, 720, 26), "empty": (1280, 720, 24),
}


def fixture(mode, index, font_path):
    def font(size):
        return ImageFont.truetype(str(font_path), size)

    w, h, size = SCENES[mode]
    seed = random.Random(19 + index)
    pixels = np.random.default_rng(index + 6).integers(10, 235, (16, 24, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).resize((w, h), Image.Resampling.BICUBIC)
    bg = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = seed.randrange(w), seed.randrange(h)
        rect = x, y, x + seed.randrange(w // 2), y + seed.randrange(h // 2)
        bg.ellipse(rect, tuple(seed.randrange(220) for _ in range(3)))
    if mode == "empty":
        return image, ""

    draw = ImageDraw.Draw(image, "RGBA")
    x, y = w // 13, int(h * 0.67)
    name, first, second = LINES[index]
    panel, ink = (36, 48, 75, 218), (249, 249, 255)
    if mode == "light":
        panel, ink = (252, 241, 218, 235), (21, 34, 59)
    if mode == "busy":
        panel = (12, 15, 16, 26)
    if mode == "pale":
        panel, ink = (55, 65, 86, 245), (122, 132, 158)
    style = dict(fill=ink, anchor="lt", stroke_width=int(mode == "busy"), stroke_fill=(5, 12, 15))
    draw.rectangle((0, y - 2 * size, w, h), panel)
    if mode == "long":
        text = (LONG + first)[:(36, 44, 48, 51, 55, 60)[index]]
        draw.text((x, y), text, font=font(size), **style)
        return image, text

    name_size = round(size * (0.57 if mode == "name" else 0.83))
    draw.text((x, y - round(size * 1.6)), name, font=font(name_size), **style)
    if mode == "ruby":
        first = "突然、背後で鐘の音が響いた。"
        draw.text((x, y - round(size * 0.55)), "とつぜん", font=font(size // 2 - 1), **style)
    for row, text in enumerate((first, second)):
        draw.text((x, y + row * round(size * 1.45)), text, font=font(size), **style)
    if mode == "blurry":
        image = image.filter(ImageFilter.GaussianBlur(0.65))
    if mode == "lowres":
        image = image.resize((w * 2, h * 2), Image.Resampling.NEAREST)
    return image, "\n".join((name, first, second))


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        previous, row = row, [i + 1]
        for j, y in enumerate(b):
            row.append(min(previous[j + 1] + 1, row[-1] + 1, previous[j] + (x != y)))
    return row[-1]


def report(name, rows):
    for scene in (*SCENES, "total"):
        values = [row[1:] for row in rows if scene in (row[0], "total")]
        edits, lengths, flags, times = zip(*values)
        cer = f"{sum(edits) / sum(lengths):.2%}" if sum(lengths) else "-"
        print(f"{name:8} {scene:8} {edits.count(0):2}/{len(values):2} exact  "
              f"{sum(edits):3}/{sum(lengths):4} edits {cer:>6}  {sum(flags):2} uncertain  "
              f"median {statistics.median(times):5.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--model-dir", type=Path, default=local_ocr.MeikiReader().model_dir)
    args = parser.parse_args()
    paths = tuple(args.model_dir / model.filename for model in local_ocr.MODELS)
    if not all(local_ocr._verified(path, model) for path, model in zip(paths, local_ocr.MODELS)):
        parser.error("Install the verified local Meiki models before running this offline benchmark.")
    fonts = [args.fonts / name for name in FONTS]
    if missing := [font.name for font in fonts if not font.is_file()]:
        parser.error("Missing Japanese fonts for the fixed benchmark: " + ", ".join(missing))

    # The baseline uses the old RGB conversion and Meiki's original line
    # pipeline. Both readers retain VNTL's existing cursor filter and thresholds.
    baseline = local_ocr._create_engine(paths, 4)
    baseline._process_recognition_pipeline = super(type(baseline), baseline)._process_recognition_pipeline

    def previous(image):
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        return local_ocr._to_result(baseline.run_ocr(bgr), image.width, image.height, image)

    current = local_ocr.MeikiReader(args.model_dir)
    current._engine = local_ocr._create_engine(paths, 4)
    readers = (previous, current.recognize)
    records = ([], [])
    for read in readers:
        read(Image.new("RGB", (320, 240)))
    for mode in SCENES:
        for i, font in enumerate(fonts):
            image, reference = fixture(mode, i, font)
            reference = normalize(reference)
            for side in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                result = readers[side](image)
                ms = (time.perf_counter() - start) * 1000
                edits = distance(reference, normalize(result.text))
                records[side].append((mode, edits, len(reference), result.uncertain, ms))
    report("before", records[0])
    report("after", records[1])


if __name__ == "__main__":
    main()
