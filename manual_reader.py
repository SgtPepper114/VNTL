"""On-demand vision and translation with local evidence and strict fallbacks."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import logging
import re
import unicodedata

from PIL import Image, ImageChops, ImageDraw

from compact_context import TRANSLATION_RULES, evidence, terms_for
from local_ocr import MODELS, MeikiReader, OCRResult
from manual_quality import review

logger = logging.getLogger(__name__)

_VISION = TRANSLATION_RULES + """
只返回 JSON 对象，依次三个字符串：
japanese 逐字抄本图日文对白、旁白、姓名和选项，保留标点换行，忽略浮窗与模拟器，不润色或从历史补字。
scene 一句简短中文描述本图环境和人物神态，不沿用旧景。
chinese 逐行译 japanese。看不清写[判读不明]，对应译[辨认不清]。无台词则原文译文留空。"""
_TEXT = TRANSLATION_RULES + "\n只输出末尾标记后原文的逐行译文。"


@dataclass
class Frame:
    image: Image.Image
    ocr: OCRResult
    confirmed: bool = False
    reason: str = "no_anchor"


def _normalized(text):
    return unicodedata.normalize("NFKC", text).strip()


def _advance_motion(old, new, bounds):
    """Recognize a vertically bobbing advance triangle on a flat dialogue panel.

    Compare both silhouettes. A small dirty rectangle on its own is never
    sufficient (e.g. another digit, choice marker or part of a portrait).
    """
    x, y, right, bottom = bounds
    w, h = new.size
    if (x < .83 * w or y < .80 * h or right - x > min(.10 * w, .13 * h)
            or bottom - y > .12 * h or x < 3 or right > w - 3 or bottom > h - 3):
        return False
    import numpy as np
    # Include an unchanged border and the intersection of the two shapes.
    area = (x - 3, y - 3, right + 3, bottom + 3)
    shapes = []
    for image in (old, new):
        pixels = np.asarray(image.crop(area), dtype=np.int16)
        background = pixels[0, 0]
        delta = np.abs(pixels - background).max(axis=2)
        if max(delta[0].max(), delta[-1].max(), delta[:, 0].max(), delta[:, -1].max()) > 12:
            return False
        yy, xx = np.where(delta >= 55)
        if not len(xx):
            return False
        top, left = int(yy.min()), int(xx.min())
        ink = delta[top:yy.max()+1, left:xx.max()+1] >= 55
        height, width = ink.shape
        if not (5 <= height <= h * .055 and 1.25 <= width / height <= 2.8):
            return False
        rows = ink.sum(axis=1)
        left_padding = ink.argmax(axis=1)
        right_padding = ink[:, ::-1].argmax(axis=1)
        if (rows[0] < width * .8 or rows[-1] > width * .32
                or not .40 <= ink.mean() <= .67 or (np.diff(rows) > 1).any()
                or (rows == 0).any() or np.abs(left_padding - right_padding).max() > 2
                or np.abs(rows - np.linspace(rows[0], rows[-1], height)).max() > max(2, width * .2)
                or (np.diff(ink.astype(int), axis=1) == 1).sum(axis=1).max() > 1):
            return False
        # Only DCT blocks containing the cursor can have changed. The
        # capture encoder uses JPEG 4:4:4, with independent 8x8 blocks.
        blocks = set(zip((yy + area[1]) // 8, (xx + area[0]) // 8))
        shapes.append((top, left, ink, background, pixels[yy, xx], blocks))
    (y1, x1, a, bg1, fg1, blocks1), (y2, x2, b, bg2, fg2, blocks2) = shapes
    if not (x1 == x2 and 0 < abs(y1 - y2) <= a.shape[0] and np.array_equal(a, b)
            and np.array_equal(bg1, bg2) and np.abs(fg1 - fg2).max() <= 24
            and np.abs(fg1.mean(axis=0) - fg2.mean(axis=0)).max() <= 3):
        return False
    dirty = ImageChops.difference(old.crop(area), new.crop(area))
    draw = ImageDraw.Draw(dirty)
    for row, col in blocks1 | blocks2:
        x0, y0 = int(col * 8) - area[0], int(row * 8) - area[1]
        draw.rectangle((x0, y0, x0 + 7, y0 + 7), fill=0)
    return dirty.getbbox() is None


def _dialogue_label(text):
    match = re.match(r"^([ァ-ヿー・A-Za-z.一-龥々]{2,22})[:：\n]", text)
    return match[1] if match else ""


def _change_kind(old, new):
    if old.image.size != new.image.size:
        return "size"
    width, height = new.image.size
    diff = ImageChops.difference(old.image, new.image)
    draw = ImageDraw.Draw(diff)
    for frame in (old, new):
        boxes = frame.ocr.boxes
        if not boxes or len(boxes) > 4 or len(boxes) != len(frame.ocr.text.splitlines()):
            return "layout"
        if (re.search(r"(?m)^[ \t　]*(?:[①-⑳▶▷►◆●■]|(?:[0-9０-９]+|[A-Za-z])[.．、:：)）])", frame.ocr.text)
                or (len(boxes) > 1 and not re.search(r"[。！？!?…」』]", frame.ocr.text))):
            return "choices"
        for x, y, right, bottom in boxes:
            # Never mask portraits, large menus, scene art or vertical writing.
            if (not (0 <= x < right <= width and height * .55 <= y < bottom <= height)
                    or bottom - y > height * .13 or right - x <= bottom - y):
                return "layout"
            draw.rectangle((x - 12, y - 12, right + 12, bottom + 12), fill=0)
    bounds = diff.getbbox()
    if bounds is None:
        return "static"
    # Require dialogue punctuation on both pages for this exception. Never
    # relax image comparison on menus, or mask an arbitrary screen corner.
    if (_dialogue_label(old.ocr.text) == _dialogue_label(new.ocr.text)
            and all(re.search(r"[。！？!?…」』]$", f.ocr.text.strip()) for f in (old, new))
            and _advance_motion(old.image, new.image, bounds)):
        return "advance"
    return "scene"


def _only_text_changed(old, new):
    return _change_kind(old, new) in ("static", "advance")


def _dialogue_ocr(result, size):
    """Discard only known standalone HUD labels well above the dialogue.

    Their pixels are still compared as part of the scene. Never remove a
    row that could be a bottom option or is not in a known screen corner.
    """
    lines = result.text.splitlines()
    if len(lines) != len(result.boxes) or len(lines) < 2:
        return result
    w, h = size
    keep = [(line, box) for line, box in zip(lines, result.boxes)
            if not (w * .75 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h * .18
                    and _normalized(line).upper() in {"SKIP", "AUTO", "LOG"})]
    if not keep or len(keep) == len(lines) or any(b[1] < h * .55 for _, b in keep):
        return result
    return OCRResult("\n".join(line for line, _ in keep), result.confidence,
                     tuple(b for _, b in keep), result.uncertain)


def inspect_frame(reader, jpeg, previous):
    """Runs on the same serialized executor as continuous Meiki inference."""
    if not all((reader.model_dir / asset.filename).is_file() for asset in MODELS):
        return None  # On-demand mode must not block on a first-run model download.
    if isinstance(reader, MeikiReader) and not reader.warm_cached():
        return None  # Corrupt assets must not start a repair during manual capture.
    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
        rgb = image.convert("RGB")
    result = _dialogue_ocr(reader.recognize(rgb), rgb.size)
    frame = Frame(rgb, result)
    if not previous:
        return frame
    if result.uncertain or result.confidence < .92 or len(result.text.strip()) < 6:
        frame.reason = "confidence"
        return frame
    frame.reason = _change_kind(previous, frame)
    if frame.reason in ("static", "advance"):
        alternate = rgb.resize((round(rgb.width * .86), round(rgb.height * .86)), Image.Resampling.LANCZOS)
        check = _dialogue_ocr(reader.recognize(alternate), alternate.size)
        frame.confirmed = (not check.uncertain and check.confidence >= .88
                           and check.text == result.text)
        if not frame.confirmed:
            frame.reason = "scale_disagreement"
    return frame


@dataclass
class ScreenCache:
    """An exact frame refers to a saved line, never a second copy of its text."""

    key: tuple | None = None
    ref: tuple | None = None

    def bind(self, key, line):
        self.key = key
        self.ref = (line.observation_id, line.revision) if line else None

    def matches(self, key, line):
        return (self.key == key and line is not None and bool(line.jp)
                and self.ref == (line.observation_id, line.revision))

    def memory_edited(self, context):
        # Rebind only across this edit, never across a route, target or settings
        # change. Repeating the same capture must not overwrite a correction.
        last = context.history[-1] if context.history else None
        if (self.key and self.key[0] + 1 == context.epoch and last
                and self.ref and self.ref[0] == last.observation_id):
            self.bind((context.epoch, *self.key[1:]), last)
        else:
            self.bind(None, None)


class ManualReader:
    """Optional single-request path. The main loop owns the memory commit."""
    def __init__(self, cfg, context, translator, inspect):
        self.cfg, self.context = cfg, context
        self.tr, self.inspect = translator, inspect
        self.previous = None
        self.screen_cache = ScreenCache()

    def enabled(self):
        cfg = self.cfg
        return (cfg.manual_reader != "separate" and not cfg.translator_system_prompt
                and not cfg.descriptor_system_prompt
                and cfg.translator_provider == cfg.descriptor_provider == "deepseek"
                and cfg.translator_model == cfg.descriptor_model)

    def reset(self):
        self.previous = None
        self.screen_cache.bind(None, None)

    def memory_edited(self):
        self.previous = None
        self.screen_cache.memory_edited(self.context)

    async def read(self, jpeg, current):
        if not self.enabled():
            jp, scene = await self.tr.read_screen(jpeg)
            return jp, scene, None
        epoch = self.context.epoch
        previous, self.previous = self.previous, None
        prev = None
        if previous and previous[0] == epoch and self.cfg.manual_reader == "smart" and self.context.history:
            last = self.context.history[-1]
            if (last.jp, last.scene_description) == previous[1:3]:
                prev = previous[3]
        try:
            frame = await self.inspect(jpeg, prev)
        except Exception as exc:
            logger.info("Skipping local screen hints (%s)", type(exc).__name__)
            frame = None
        if not current():
            return "", "", None
        hint = frame.ocr.text if frame else ""
        if frame and frame.confirmed and prev:
            logger.info("Manual screen route=text reason=%s", frame.reason)
            scene = previous[2]
            jp = hint
            # Match a visual name separator already established on this screen.
            if "：" in previous[1] and ":" in prev.ocr.text:
                jp = re.sub(r"^([^\n:]{1,14}):", r"\1：", jp)
            zh = await self._text(jp, scene)
            if not current():
                return "", "", None
            return jp, scene, await self._checked(jp, scene, zh)

        logger.info("Manual screen route=vision reason=%s",
                    frame.reason if frame else "ocr_unavailable")
        # Unreliable local readings can still recall a term, but should
        # never narrow the context provided for an image.
        reliable = frame and not frame.ocr.uncertain and frame.ocr.confidence >= .92
        data, sent = evidence(self.cfg, self.context, hint, focus_hint=bool(reliable))
        # Vision models sometimes paraphrase polite expressions when copying.
        # Supply only short, high-confidence candidates and keep the image authoritative.
        if (frame and not frame.ocr.uncertain and frame.ocr.confidence >= .95
                and 6 <= len(hint) <= 160 and re.search(r"[ぁ-ヿ一-龥]", hint)):
            data["本地识字候选（逐字核对原图，禁止润色）"] = hint
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "参考资料 " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))},
            self.tr._image_content("deepseek", jpeg),
        ]}]
        result = await self.tr._call(
            "deepseek", self.cfg.descriptor_model, _VISION, messages, role="screen_translation",
            max_tokens=min(self.cfg.descriptor_max_tokens, self.cfg.translator_max_tokens))
        if not current():
            return "", "", None
        try:
            jp, scene, zh = self.tr._parse_screen_result(result, combined=True)
        except ValueError as exc:
            # One bounded recovery through the separate, strict transcription path.
            logger.warning("Invalid joint screen result (%s), retrying as separate OCR and translation",
                           getattr(exc, "category", "invalid"))
            jp, scene = await self.tr.read_screen(jpeg)
            return jp, scene, None
        if not jp:
            return "", scene, None
        if (frame and scene and not frame.ocr.uncertain and frame.ocr.confidence >= .88
                and _normalized(jp) == _normalized(hint)):
            # A new image call is required after each text-only turn. This bounds
            # the lifetime of visual evidence and avoids chaining OCR errors.
            self.previous = epoch, jp, scene, frame
        if self.cfg.manual_reader == "smart" and frame and not self.previous:
            reason = ("scene_empty" if not scene else "confidence" if
                      frame.ocr.uncertain or frame.ocr.confidence < .88 else "transcription")
            logger.info("Manual screen reuse blocked reason=%s", reason)
        return jp, scene, await self._checked(jp, scene, zh, sent)

    async def _checked(self, jp, scene, zh, sent=None):
        # The image may contain terms that were absent from local OCR. Recheck
        # against the actual source, including on the text-only route.
        params = dict(scene=scene, terms=terms_for(self.cfg.glossary, jp),
                      notes=self.cfg.game_notes, history=self.context.history)
        first = review(jp, zh, sent=sent, **params)
        if not first.issues:
            return first.text
        logger.info("Screen translation text repair: %s", ",".join(first.issues))
        repaired = review(jp, await self._text(jp, scene, repair=True), **params)
        best = repaired if repaired.penalty <= first.penalty else first
        if not best.text:
            raise RuntimeError("模型没有返回译文，请重试。")
        if best.issues:
            logger.info("Screen translation unresolved: %s", ",".join(best.issues))
        return best.text

    async def _text(self, jp, scene, *, repair=False):
        data, _ = evidence(self.cfg, self.context, jp, scene=scene)
        data = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        messages = [{"role": "user", "content": f"参考资料 {data}\n[TRANSLATE THIS:]\n{jp}"}]
        prompt = _TEXT
        if repair:
            prompt += (f"\n逐行对应，输出 {len(jp.splitlines())} 行，逐一核对姓名栏、固定译法和选项。"
                       "每个 [判读不明] 原位译为 [辨认不清]。")
        return await self.tr._call("deepseek", self.cfg.translator_model, prompt, messages,
                                   max_tokens=self.cfg.translator_max_tokens, role="translation")
