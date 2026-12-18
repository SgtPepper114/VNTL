"""Horizontal recognition regressions. No network, ONNX sessions or fonts."""
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

import local_ocr as ocr


def line(text="", left=0, top=0, size=20, score=0.95):
    return {
        "text": text, "is_vertical": False,
        "chars": [
            {"char": ch, "conf": score, "bbox": [x, top, x + size, top + size]}
            for ch, x in zip(text, range(left, left + size * len(text), size))
        ],
    }


class EnhancedOCRTests(unittest.TestCase):
    def test_bgr_pixels_match_pillow_conversion(self):
        for mode in ("RGB", "RGBA", "L", "P"):
            with self.subTest(mode=mode):
                image = Image.new("RGB", (2, 3), (111, 87, 42)).convert(mode)
                actual = ocr._image_as_bgr(image)
                self.assertEqual(actual.shape, (3, 2, 3))
                self.assertTrue(actual.flags.c_contiguous)
                self.assertEqual(tuple(actual[0, 0]), image.convert("RGB").getpixel((0, 0))[::-1])

    def test_long_line_merges_overlapping_crops_with_absolute_boxes_and_confidence(self):
        original = line("昨日の新聞には雨と書かれていた。" * 4, left=10, top=30)
        original["chars"][21]["conf"] = 0.4
        boxes = [{"bbox": [0, 0, 20, 200]}, {"bbox": [10, 30, 1290, 50]}]
        results = [{"is_vertical": True}, line()]

        def read(crops):
            self.assertEqual(len(crops), 3)
            out = []
            for crop in crops:
                x, _, right, _ = crop["bbox"]
                self.assertLessEqual(right - x, 30 * 20)
                chars = [c for c in original["chars"] if x <= c["bbox"][0] and c["bbox"][2] <= right]
                out.append({"text": "".join(c["char"] for c in chars), "chars": chars})
            return out

        ocr._read_horizontal(read, boxes, [1], results, (100, 1400))
        self.assertEqual(results[0], {"is_vertical": True})
        self.assertEqual(results[1], original)
        result = ocr._to_result(results, 1400, 100)
        self.assertTrue(result.uncertain)
        self.assertEqual(result.boxes, ((10, 30, 1290, 50),))

    def test_short_lines_do_not_trigger_additional_inference(self):
        boxes = [{"bbox": [20, 20, 100, 40]}]
        read = Mock(return_value=[line("「声」", left=20, top=20)])
        results = [line()]
        ocr._read_horizontal(read, boxes, [0], results, (60, 120))
        read.assert_called_once_with(boxes)
        self.assertEqual(results[0]["text"], "「声」")

    def test_missing_quote_or_first_glyph_requires_otherwise_matching_observation(self):
        for original, result in (("雪だ」", "「雪だ」"), ("雪です", "『雪です』"), ("「だ」", "「雪だ」")):
            with self.subTest(original=original):
                raw = line(original, left=28, top=20)
                if original.startswith("「"):
                    raw["chars"][0]["bbox"] = [20, 20, 30, 40]
                read = Mock(side_effect=[[raw], [line(result, left=10, top=20)]])
                out = [line()]
                ocr._read_horizontal(read, [{"bbox": [20, 20, 100, 40]}], [0], out, (60, 104))
                self.assertEqual(out[0]["text"], result)
                left, _, right, _ = read.call_args.args[0][0]["bbox"]
                self.assertLess(left, 20)
                self.assertGreaterEqual(left, 0)
                self.assertLessEqual(right, 104)
        for candidate in ("「雨だ」", "「雪だ』", "「「雪だ」", "「雪」", ""):
            self.assertFalse(ocr._better_read(line("雪だ」"), line(candidate)))
        self.assertFalse(ocr._better_read(line("雪だ」"), line("「雪だ」", score=0.3)))
        self.assertFalse(ocr._better_read(line("「雪だ」"), line("「「雪だ」")))

    def test_name_retry_rejects_missing_or_multiple_changed_characters(self):
        original = line("十瀬", score=0.75)
        self.assertTrue(ocr._better_read(original, line("七瀬")))
        self.assertFalse(ocr._better_read(original, line("七")))
        self.assertFalse(ocr._better_read(original, line("七海")))
        self.assertFalse(ocr._better_read(original, line("七瀬", score=0.78)))
        original["chars"][0]["conf"] = 0.97
        self.assertFalse(ocr._better_read(original, line("七瀬")))

    def test_weak_text_is_retried_in_a_single_bounded_batch(self):
        results = [line() for _ in range(20)]
        boxes = [{"bbox": [0, i * 20, 40, i * 20 + 20]} for i in range(20)]
        read = Mock(side_effect=lambda batch: [line("名前", score=0.3) for _ in batch])
        ocr._read_horizontal(read, boxes, list(range(20)), results, (400, 40))
        self.assertEqual([len(call.args[0]) for call in read.call_args_list], [20, 4])
        self.assertTrue(ocr._to_result(results, 40, 400).uncertain)

    def test_only_tightly_aligned_small_hiragana_above_kanji_is_suppressed(self):
        base = line("突然、空が暗くなった。", top=20)
        ruby = line("とつぜん", top=9, size=10)
        boxes = [{"bbox": [0, 9, 40, 19]}, {"bbox": [0, 20, 220, 40]}]
        results = [line(), line()]
        ocr._read_horizontal(lambda _: [ruby, base], boxes, [0, 1], results, (60, 240))
        self.assertEqual(ocr._to_result(results, 240, 60).text, base["text"])
        for speaker in (line("ゆき", top=9, size=10), line("しおり", size=10),
                        line("ミユキ", top=9, size=10), line("とつぜん", left=10, top=9, size=10),
                        line("とつぜん", top=20, size=10), line("とつぜん", size=20)):
            self.assertFalse(ocr._is_furigana(speaker, base))
        self.assertFalse(ocr._is_furigana(ruby, line("とつぜん", top=20)))
        self.assertFalse(ocr._is_furigana(ruby, line("突然", top=20, score=0.3)))

    def test_zoom_only_retries_two_weak_tiny_rows_and_retains_absolute_coordinates(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        boxes = [{"bbox": [100, y, 132, y + 16]} for y in range(600, 700, 20)]
        lines = [line("列重", 100, box["bbox"][1], size=16) for box in boxes]
        for row in lines[1:]:
            row["chars"][1]["conf"] = 0.3
        read = Mock(return_value=[line("列車"), line("列車")])
        ocr._zoom_weak_lines(read, image, boxes, list(range(5)), lines)
        self.assertEqual(read.call_count, 2)
        views, zoom = read.call_args.args
        self.assertEqual(zoom.shape[:2], (64, 96))
        self.assertNotEqual(views[0], views[1])
        self.assertEqual([row["text"] for row in lines], ["列重", "列車", "列車", "列重", "列重"])
        self.assertEqual(lines[1]["chars"][1]["bbox"], [116, 620, 132, 636])
        read.reset_mock()
        ocr._zoom_weak_lines(read, image[:720, :960], boxes, list(range(5)), lines)
        read.assert_not_called()

    def test_zoom_requires_agreement_and_will_not_remove_a_weak_kanji(self):
        image = np.zeros((60, 120, 3), dtype=np.uint8)
        for a, b in (("列車", "列重"), ("列", "列"), ("車重", "車重"), ("", "")):
            raw = line("列重", size=16)
            raw["chars"][1]["conf"] = 0.2
            ocr._zoom_line(Mock(return_value=[line(a), line(b)]), image, [0, 0, 32, 16], raw)
            self.assertEqual(raw["text"], "列重")
        raw = line("千葉、", size=16)
        raw["chars"][-1]["conf"] = 0.3
        read = Mock(return_value=[line("千葉"), line("千葉")])
        ocr._zoom_line(read, image, [0, 0, 48, 16], raw)
        self.assertEqual(raw["text"], "千葉、")
        ocr._zoom_line(read, image, [0, 0, 48, 16], raw, nameplate=True)
        self.assertEqual(raw["text"], "千葉")
        self.assertEqual(len(raw["chars"]), 2)


if __name__ == "__main__":
    unittest.main()
