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
from local_ocr import MODELS, OCRResult

logger = logging.getLogger(__name__)

_VISION = TRANSLATION_RULES + """
先识字再翻译，只返回 JSON 对象，字段依次为 japanese、scene、chinese，值均为字符串。
japanese 仅逐字抄录本图可见的日文对白、旁白、姓名和选项，保留标点、换行和顺序，忽略模拟器与浮窗。不按译法改字，不从历史补字。看不清用 [判读不明]，译文对应 [辨认不清]。
scene 用一句短中文描述本图可见环境、人物神态，没证据不指名。chinese 仅翻译 japanese。没台词时原文和译文均留空。"""
_TEXT = TRANSLATION_RULES + "\n仅返回最后标记后的原文的中文译文，不加注释。"


@dataclass
class Frame:
    image: Image.Image
    ocr: OCRResult
    confirmed: bool = False


def _normalized(text):
    return unicodedata.normalize("NFKC", text).strip()


def _only_text_changed(old, new):
    """Allow image-free translation only on an otherwise pixel-identical screen."""
    if old.image.size != new.image.size:
        return False
    width, height = new.image.size
    diff = ImageChops.difference(old.image, new.image)
    draw = ImageDraw.Draw(diff)
    for frame in (old, new):
        boxes = frame.ocr.boxes
        if not boxes or len(boxes) > 4 or len(boxes) != len(frame.ocr.text.splitlines()):
            return False
        for x, y, right, bottom in boxes:
            # Never mask portraits, large menus, scene art or vertical writing.
            if y < height * .55 or bottom - y > height * .13 or right - x <= bottom - y:
                return False
            draw.rectangle((x - 12, y - 12, right + 12, bottom + 12), fill=0)
    return diff.getbbox() is None


def inspect_frame(reader, jpeg, previous):
    """Runs on the same serialized executor as continuous Meiki inference."""
    if not all((reader.model_dir / asset.filename).is_file() for asset in MODELS):
        return None  # On-demand mode must not block on a first-run model download.
    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
        rgb = image.convert("RGB")
    result = reader.recognize(rgb)
    frame = Frame(rgb, result)
    if (previous and not result.uncertain and result.confidence >= .92
            and len(result.text.strip()) >= 6 and _only_text_changed(previous, frame)):
        alternate = rgb.resize((round(rgb.width * .86), round(rgb.height * .86)), Image.Resampling.LANCZOS)
        check = reader.recognize(alternate)
        frame.confirmed = (not check.uncertain and check.confidence >= .88
                           and check.text == result.text)
    return frame


class ManualReader:
    """Optional single-request path. The main loop owns the memory commit."""
    def __init__(self, cfg, context, translator, inspect):
        self.cfg, self.context = cfg, context
        self.tr, self.inspect = translator, inspect
        self.previous = None

    def enabled(self):
        cfg = self.cfg
        return (cfg.manual_reader != "separate" and not cfg.translator_system_prompt
                and not cfg.descriptor_system_prompt
                and cfg.translator_provider == cfg.descriptor_provider == "deepseek"
                and cfg.translator_model == cfg.descriptor_model)

    def reset(self):
        self.previous = None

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
            scene = previous[2]
            jp = hint
            # Match a visual name separator already established on this screen.
            if "：" in previous[1] and ":" in prev.ocr.text:
                jp = re.sub(r"^([^\n:]{1,14}):", r"\1：", jp)
            return jp, scene, await self._text(jp, scene)

        data, sent = evidence(self.cfg, self.context, hint)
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
        except ValueError:
            # One bounded recovery through the separate, strict transcription path.
            logger.warning("Invalid joint screen result, retrying as separate OCR and translation")
            jp, scene = await self.tr.read_screen(jpeg)
            return jp, scene, None
        if not jp:
            return "", scene, None
        if (frame and scene and not frame.ocr.uncertain and frame.ocr.confidence >= .88
                and _normalized(jp) == _normalized(hint)):
            # A new image call is required after each text-only turn. This bounds
            # the lifetime of visual evidence and avoids chaining OCR errors.
            self.previous = epoch, jp, scene, frame
        actual = terms_for(self.cfg.glossary, jp)
        # A visual reading may differ from the candidate used to select terms.
        # Recover any missing glossary instructions using the actual source.
        if (not zh or any(sent.get(k) != v or v not in zh for k, v in actual.items()
                          if not any(k != longer and k in longer for longer in actual))
                or zh.count("\n") != jp.count("\n")
                or ("[判读不明]" in jp and "[辨认不清]" not in zh)):
            zh = await self._text(jp, scene)
        return jp, scene, zh

    async def _text(self, jp, scene):
        data, _ = evidence(self.cfg, self.context, jp, scene=scene)
        data = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        messages = [{"role": "user", "content": f"参考资料 {data}\n[TRANSLATE THIS:]\n{jp}"}]
        return await self.tr._call("deepseek", self.cfg.translator_model, _TEXT, messages,
                                   max_tokens=self.cfg.translator_max_tokens, role="translation")
