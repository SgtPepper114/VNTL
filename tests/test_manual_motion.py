"""Conservative scene reuse on synthetic, non-game dialogue frames."""
import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image, ImageChops, ImageDraw

from local_ocr import MODELS, OCRResult
from manual_reader import Frame, _advance_motion, _change_kind, _dialogue_ocr, inspect_frame


SIZE = (640, 360)
BOX = (35, 240, 298, 274)
HUD = (532, 12, 612, 33)
OLD = "ミオ：一緒に帰ろう。"
NEW = "ミオ：もう行くの？"


def panel(top=310, x=570, side=10, shape="advance", ink="white"):
    image = Image.new("RGB", SIZE, (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.ellipse((290, 40, 350, 135), fill=(230, 190, 150))
    if shape == "advance":
        draw.polygon([(x - side, top), (x + side, top), (x, top + side)], fill=ink)
    elif shape == "rectangle":
        draw.rectangle((x - side, top, x + side, top + side), fill=ink)
    elif shape == "up":
        draw.polygon([(x - side, top + side), (x + side, top + side), (x, top)], fill=ink)
    return image


def frame(image, text=OLD, boxes=(BOX,)):
    return Frame(image, OCRResult(text, .98, boxes))


def jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class MotionTests(unittest.TestCase):
    def test_vertical_triangle_and_text_change_is_allowed_both_ways(self):
        old, new = panel(), panel(313)
        new.putpixel((120, 251), (255, 255, 255))
        a, b = frame(old), frame(new, NEW)
        self.assertEqual(_change_kind(a, b), "advance")
        self.assertEqual(_change_kind(b, a), "advance")
        self.assertEqual(_change_kind(a, frame(old.copy(), NEW)), "static")

    def test_one_pixel_outside_dialogue_requires_vision_even_with_triangle(self):
        for top in (310, 313):
            for point in ((322, 86), (45, 177), (555, 94), (547, 326)):
                with self.subTest(top=top, point=point):
                    changed = panel(top)
                    r, g, b = changed.getpixel(point)
                    changed.putpixel(point, (r + 1, g, b))
                    self.assertEqual(_change_kind(frame(panel()), frame(changed, NEW)), "scene")

    def test_shape_position_and_motion_constraints(self):
        for kwargs in ({"shape": "rectangle"}, {"shape": "up"}, {"x": 475},
                       {"side": 2}, {"side": 24}, {"x": 628}, {"ink": (24, 24, 24)}):
            with self.subTest(**kwargs):
                a, b = panel(**kwargs), panel(313, **kwargs)
                self.assertFalse(_advance_motion(a, b, ImageChops.difference(a, b).getbbox()))
        for changed in (panel(313, x=571), panel(326), panel(313, side=9),
                        panel(313, ink="red"), panel(shape="none")):
            self.assertEqual(_change_kind(frame(panel()), frame(changed, NEW)), "scene")
        self.assertEqual(_change_kind(frame(panel(275)), frame(panel(278), NEW)), "scene")

    def test_extra_ink_or_nonuniform_border_is_not_an_advance(self):
        changed = panel(313)
        changed.putpixel((555, 314), (150, 150, 150))
        self.assertEqual(_change_kind(frame(panel()), frame(changed, NEW)), "scene")
        a, b = panel(), panel(313)
        for image in (a, b):
            image.putpixel((557, 310), (180, 160, 120))
        self.assertEqual(_change_kind(frame(a), frame(b, NEW)), "scene")

    def test_off_center_wedge_and_block_letters_do_not_count_as_triangles(self):
        def sprite(rows, top):
            image = panel(shape="none")
            draw = ImageDraw.Draw(image)
            for i, (left, right) in enumerate(rows):
                draw.line((560 + left, top + i, 560 + right, top + i), fill="white")
            return image

        for name, rows in (
            ("wedge", [(0, x) for x in range(20, 0, -2)]),
            ("corner", [(0, 19)] * 5 + [(0, 1)] * 5),
            ("letter T", [(0, 19)] * 4 + [(9, 10)] * 6),
        ):
            with self.subTest(name=name):
                a, b = sprite(rows, 310), sprite(rows, 313)
                self.assertFalse(_advance_motion(a, b, ImageChops.difference(a, b).getbbox()))

    def test_triangle_on_a_menu_or_unfinished_dialogue_is_not_enough(self):
        for previous, current in ((OLD, "前の画面に戻る"), ("オプション", NEW), ("はい", "いいえ")):
            with self.subTest(previous=previous, current=current):
                kind = _change_kind(frame(panel(), previous), frame(panel(313), current))
                self.assertNotIn(kind, ("advance", "static"))

    def test_numbered_and_unpunctuated_choices_are_blocked_even_on_a_static_panel(self):
        for top in (310, 313):
            with self.subTest(top=top):
                a, b = frame(panel(), "①図書館へ行く？"), frame(panel(top), "②家に帰る？")
                self.assertNotIn(_change_kind(a, b), ("advance", "static"))
                boxes = ((34, 205, 130, 233), BOX)
                menu = frame(panel(top), "読む\n戻る", boxes)
                self.assertNotIn(_change_kind(frame(panel()), menu), ("advance", "static"))

    def test_new_speaker_requires_a_fresh_scene_even_if_the_triangle_is_the_only_motion(self):
        boxes = ((34, 205, 130, 233), BOX)
        old = frame(panel(), "ミオ\n一緒に帰ろう。", boxes)
        same = frame(panel(313), "ミオ\nもう行くの？", boxes)
        other = frame(panel(313), "ユキ\nもう行くの？", boxes)
        self.assertEqual(_change_kind(old, same), "advance")
        self.assertNotIn(_change_kind(old, other), ("advance", "static"))
        for prefix in ("ユキ：", "ユキ:"):
            with self.subTest(prefix=prefix):
                next_line = frame(panel(313), prefix + "もう行くの？")
                self.assertNotIn(_change_kind(frame(panel()), next_line), ("advance", "static"))

    def test_latin_abbreviation_in_a_name_is_not_an_option_marker(self):
        boxes = ((34, 205, 130, 233), BOX)
        a = frame(panel(), "Dr.ロイ\n一緒に帰ろう。", boxes)
        b = frame(panel(313), "Dr.ロイ\nもう行くの？", boxes)
        self.assertEqual(_change_kind(a, b), "advance")

    def test_only_horizontal_dialogue_boxes_in_the_lower_screen_can_be_masked(self):
        a = frame(panel())
        for boxes in ((), (BOX, BOX), ((38, 137, 246, 168),), ((55, 236, 69, 269),),
                      ((-1, 240, 150, 270),), ((24, 231, 641, 258),),
                      ((65, 232, 225, 300),), ((120, 240, 50, 260),)):
            with self.subTest(boxes=boxes):
                b = frame(panel(313), NEW, boxes)
                self.assertEqual(_change_kind(a, b), "layout")
                self.assertEqual(_change_kind(b, a), "layout")
        self.assertEqual(_change_kind(a, frame(panel(), "\n".join([NEW] * 5), (BOX,) * 5)), "layout")
        self.assertEqual(_change_kind(a, frame(panel().resize((768, 432)), NEW)), "size")


class HudTests(unittest.TestCase):
    def test_only_standalone_upper_right_hud_words_are_removed(self):
        for label in ("ＳＫＩＰ", "auto", " LOG "):
            with self.subTest(label=label):
                raw = OCRResult(label + "\n" + NEW, .93, (HUD, BOX), uncertain=True)
                self.assertEqual(_dialogue_ocr(raw, SIZE), OCRResult(NEW, .93, (BOX,), uncertain=True))

    def test_ambiguous_rows_are_kept(self):
        for result in (OCRResult("AUTO", .99, (HUD,)),
                       OCRResult("AUTO\nSKIP", .99, (HUD, HUD)),
                       OCRResult("SKIP\n" + NEW, .99, (BOX, BOX)),
                       OCRResult("SKIP\n" + NEW, .99, (HUD,)),
                       OCRResult("SKIP\n" + NEW, .99, ((24, 5, 104, 25), BOX)),
                       OCRResult("SKIP\n" + NEW, .99, ((700, -1, 840, 15), BOX)),
                       OCRResult("AUTO\n" + NEW, .99, ((533, 12, 698, 33), BOX)),
                       OCRResult("LOG\n" + NEW, .99, (HUD, (55, 131, 247, 161))),
                       OCRResult("AUTO MODE\n" + NEW, .99, (HUD, BOX))):
            with self.subTest(result=result):
                self.assertEqual(_dialogue_ocr(result, SIZE), result)

    def test_removed_hud_pixels_are_still_compared(self):
        raw = OCRResult("AUTO\n" + NEW, .97, (HUD, BOX))
        filtered = _dialogue_ocr(raw, SIZE)
        image = panel()
        image.putpixel((555, 18), (21, 20, 20))
        self.assertEqual(_change_kind(frame(panel()), Frame(image, filtered)), "scene")


class InspectFrameTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.reader = SimpleNamespace(model_dir=Path(root.name), recognize=Mock())
        for model in MODELS:
            (self.reader.model_dir / model.filename).touch()
        self.previous = frame(Image.open(io.BytesIO(base64.b64decode(jpeg(panel())))).convert("RGB"))
        self.current = jpeg(panel(313))
        self.primary = OCRResult("SKIP\n" + NEW, .92, (HUD, BOX))
        self.second = OCRResult("SKIP\n" + NEW, .88, ((458, 10, 526, 28), (30, 206, 256, 236)))

    def test_production_jpeg_requires_agreement_at_both_scales(self):
        self.reader.recognize.side_effect = [self.primary, self.second]
        result = inspect_frame(self.reader, self.current, self.previous)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.reason, "advance")
        self.assertEqual(result.ocr.text, NEW)
        self.assertEqual([c.args[0].size for c in self.reader.recognize.call_args_list], [SIZE, (550, 310)])

    def test_second_read_must_be_certain_and_identical_including_punctuation(self):
        for check in (OCRResult(NEW[:-1] + "。", .99, (BOX,)),
                      OCRResult(NEW, .879, (BOX,)), OCRResult(NEW, .99, (BOX,), uncertain=True)):
            with self.subTest(check=check):
                self.reader.recognize.side_effect = [self.primary, check]
                result = inspect_frame(self.reader, self.current, self.previous)
                self.assertFalse(result.confirmed)
                self.assertEqual(result.reason, "scale_disagreement")

    def test_skip_expensive_second_read_when_first_pass_cannot_be_reused(self):
        for primary, reason, previous in (
            (self.primary, "no_anchor", None),
            (OCRResult(NEW, .919, (BOX,)), "confidence", self.previous),
            (OCRResult(NEW, .99, (BOX,), uncertain=True), "confidence", self.previous),
            (OCRResult("はい。", .99, (BOX,)), "confidence", self.previous),
            (OCRResult(NEW, .99), "layout", self.previous),
        ):
            with self.subTest(reason=reason):
                self.reader.recognize.reset_mock()
                self.reader.recognize.return_value = primary
                result = inspect_frame(self.reader, self.current, previous)
                self.assertFalse(result.confirmed)
                self.assertEqual(result.reason, reason)
                self.reader.recognize.assert_called_once()
