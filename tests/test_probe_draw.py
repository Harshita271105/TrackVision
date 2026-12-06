
"""Unit tests for experiments/rtdetr_probe/probe_draw.py. Synthetic images only; no model."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from PIL import Image  # noqa: E402
from probe_draw import PALETTE, draw_detections  # noqa: E402
from probe_utils import Detection  # noqa: E402

BG = (40, 40, 40)  # not in PALETTE
RED = PALETTE[0]


def blank(width, height):
    return Image.new("RGB", (width, height), BG)


def det(box, label="person", label_id=0, score=0.9):
    return Detection(label_id=label_id, label=label, score=score, box=box)


def is_bg(pixel):
    # Small tolerance: a resized flat-colour image can differ by a rounding step.
    return all(abs(a - b) <= 2 for a, b in zip(pixel, BG))


class TestDrawDetections(unittest.TestCase):
    # ---- basic contract ---------------------------------------------------- #
    def test_returns_new_rgb_image_and_leaves_input_untouched(self):
        img = blank(100, 80)
        before = img.tobytes()
        result = draw_detections(img, [det((10, 20, 60, 70))])
        self.assertIsNot(result, img)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(img.tobytes(), before)

    def test_non_rgb_input_gives_rgb_output(self):
        for mode in ("L", "RGBA"):
            with self.subTest(mode=mode):
                result = draw_detections(Image.new(mode, (50, 50)), [])
                self.assertEqual(result.mode, "RGB")

    def test_no_detections_returns_plain_copy(self):
        img = blank(60, 40)
        result = draw_detections(img, [])
        self.assertIsNot(result, img)
        self.assertEqual(result.tobytes(), img.tobytes())

    # ---- output dimensions ------------------------------------------------- #
    def test_output_size_is_unchanged_at_scale_one(self):
        self.assertEqual(draw_detections(blank(120, 80), []).size, (120, 80))

    def test_output_size_follows_scale(self):
        self.assertEqual(draw_detections(blank(100, 40), [], scale=2.5).size, (250, 100))
        self.assertEqual(draw_detections(blank(100, 40), [], scale=0.5).size, (50, 20))

    # ---- box placement ------------------------------------------------------ #
    def test_box_edges_at_scale_one(self):
        result = draw_detections(
            blank(400, 200), [det((20, 60, 380, 160))], line_width=2, font_size=14
        )
        px = result.getpixel
        # Left, right, top (beyond the label strip) and bottom edges are drawn...
        self.assertEqual(px((20, 110)), RED)
        self.assertEqual(px((380, 110)), RED)
        self.assertEqual(px((300, 60)), RED)
        self.assertEqual(px((200, 160)), RED)
        # ...and the pixel just outside each edge is untouched.
        self.assertTrue(is_bg(px((19, 110))))
        self.assertTrue(is_bg(px((381, 110))))
        self.assertTrue(is_bg(px((300, 59))))
        self.assertTrue(is_bg(px((200, 161))))

    def test_box_is_hollow_and_outline_is_two_pixels_wide(self):
        result = draw_detections(
            blank(400, 200), [det((20, 60, 380, 160))], line_width=2, font_size=14
        )
        px = result.getpixel
        self.assertEqual(px((21, 110)), RED)      # second line of the outline
        self.assertTrue(is_bg(px((22, 110))))     # just inside the outline
        self.assertTrue(is_bg(px((200, 110))))    # centre of the box

    def test_box_edges_follow_scale(self):
        # 120x80 image at scale 3 -> 360x240; box (12, 8, 60, 40) -> (36, 24, 180, 120).
        result = draw_detections(
            blank(120, 80), [det((12, 8, 60, 40))], scale=3, line_width=2, font_size=12
        )
        self.assertEqual(result.size, (360, 240))
        px = result.getpixel
        self.assertEqual(px((36, 72)), RED)
        self.assertEqual(px((180, 72)), RED)
        self.assertEqual(px((100, 120)), RED)
        self.assertTrue(is_bg(px((35, 72))))
        self.assertTrue(is_bg(px((181, 72))))
        self.assertTrue(is_bg(px((100, 121))))
        self.assertTrue(is_bg(px((100, 72))))     # hollow centre
        self.assertTrue(is_bg(px((12, 72))))      # unscaled coordinate must NOT be drawn

    def test_reversed_box_coordinates_do_not_crash(self):
        normal = draw_detections(blank(400, 200), [det((20, 60, 80, 160))], font_size=14)
        reversed_ = draw_detections(blank(400, 200), [det((80, 160, 20, 60))], font_size=14)
        self.assertEqual(normal.tobytes(), reversed_.tobytes())

    # ---- colours ------------------------------------------------------------ #
    def test_palette_has_distinct_colours(self):
        self.assertEqual(len(set(PALETTE)), len(PALETTE))
        self.assertNotIn(BG, PALETTE)

    def test_box_colour_depends_on_label_id(self):
        cases = {0: PALETTE[0], 3: PALETTE[3], len(PALETTE): PALETTE[0], -1: PALETTE[-1]}
        for label_id, expected in cases.items():
            with self.subTest(label_id=label_id):
                result = draw_detections(
                    blank(400, 200),
                    [det((20, 60, 380, 160), label_id=label_id)],
                    line_width=2,
                    font_size=14,
                )
                self.assertEqual(result.getpixel((20, 110)), expected)

    def test_multiple_detections_are_all_drawn(self):
        dets = [
            det((20, 60, 150, 160), label="person", label_id=0),
            det((220, 60, 380, 160), label="motorbike", label_id=3),
        ]
        result = draw_detections(blank(400, 200), dets, line_width=2, font_size=14)
        self.assertEqual(result.getpixel((20, 110)), PALETTE[0])
        self.assertEqual(result.getpixel((220, 110)), PALETTE[3])

    # ---- labels ------------------------------------------------------------- #
    def test_label_strip_is_above_the_box(self):
        result = draw_detections(
            blank(400, 200), [det((20, 60, 380, 160))], line_width=2, font_size=14
        )
        px = result.getpixel
        self.assertEqual(px((20, 59)), RED)       # strip sits directly above the box
        self.assertTrue(is_bg(px((20, 19))))      # ...but not far above it

    def test_label_is_inside_the_box_when_there_is_no_room_above(self):
        near_top = draw_detections(
            blank(400, 200), [det((20, 2, 380, 160))], line_width=2, font_size=14
        )
        lower = draw_detections(
            blank(400, 200), [det((20, 60, 380, 160))], line_width=2, font_size=14
        )
        # x=22 is the first column right of the 2 px outline (x=20 and 21) and is
        # still in the label strip's left padding, before any text. In both images
        # y is 3 px below the box's top edge.
        self.assertEqual(near_top.getpixel((22, 5)), RED)    # label strip is inside the box
        self.assertTrue(is_bg(lower.getpixel((22, 63))))     # empty interior: label is above

    def test_label_is_shifted_left_to_stay_inside_the_image(self):
        result = draw_detections(
            blank(400, 200), [det((380, 100, 395, 150))], line_width=2, font_size=14
        )
        # The strip is wider than the 20 px left to the right edge, so it must end
        # at the last image column instead of running off the image.
        self.assertEqual(result.getpixel((399, 99)), RED)

    # ---- defaults and validation ------------------------------------------- #
    def test_default_line_width_grows_with_image_size(self):
        result = draw_detections(blank(3000, 2000), [det((500, 600, 2500, 1800))])
        px = result.getpixel
        self.assertEqual(px((508, 1200)), RED)    # 9th pixel of the outline
        self.assertTrue(is_bg(px((515, 1200))))

    def test_invalid_scale_raises(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(scale=bad):
                with self.assertRaises(ValueError):
                    draw_detections(blank(50, 50), [], scale=bad)

    def test_invalid_line_width_and_font_size_raise(self):
        with self.assertRaises(ValueError):
            draw_detections(blank(50, 50), [], line_width=0)
        with self.assertRaises(ValueError):
            draw_detections(blank(50, 50), [], font_size=0)


if __name__ == "__main__":
    unittest.main()
