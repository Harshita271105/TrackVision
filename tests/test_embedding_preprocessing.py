import unittest

from PIL import Image

from src.embeddings import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PADDING_COLOR,
    resize_and_pad,
)


class ResizeAndPadTests(unittest.TestCase):
    def test_returns_square_rgb_image_at_requested_size(self):
        source = Image.new("RGB", (95, 60), (220, 30, 40))

        result = resize_and_pad(source, image_size=224)

        self.assertEqual(result.size, (224, 224))
        self.assertEqual(result.mode, "RGB")

    def test_wide_image_is_proportionally_resized_and_padded_vertically(self):
        source = Image.new("RGB", (100, 50), (220, 30, 40))

        result = resize_and_pad(source, image_size=224)

        # 100:50 becomes 224:112, leaving 56 px of padding above/below.
        self.assertEqual(result.getpixel((112, 10)), DEFAULT_PADDING_COLOR)
        self.assertEqual(result.getpixel((112, 56)), (220, 30, 40))
        self.assertEqual(result.getpixel((112, 167)), (220, 30, 40))
        self.assertEqual(result.getpixel((112, 213)), DEFAULT_PADDING_COLOR)

    def test_tall_image_is_proportionally_resized_and_padded_horizontally(self):
        source = Image.new("RGB", (50, 100), (20, 180, 50))

        result = resize_and_pad(source, image_size=224)

        # 50:100 becomes 112:224, leaving 56 px of padding on each side.
        self.assertEqual(result.getpixel((10, 112)), DEFAULT_PADDING_COLOR)
        self.assertEqual(result.getpixel((56, 112)), (20, 180, 50))
        self.assertEqual(result.getpixel((167, 112)), (20, 180, 50))
        self.assertEqual(result.getpixel((213, 112)), DEFAULT_PADDING_COLOR)

    def test_square_image_has_no_padding(self):
        source = Image.new("RGB", (40, 40), (10, 20, 30))

        result = resize_and_pad(source, image_size=64)

        self.assertEqual(result.getpixel((0, 0)), (10, 20, 30))
        self.assertEqual(result.getpixel((63, 63)), (10, 20, 30))

    def test_grayscale_input_is_converted_to_rgb(self):
        source = Image.new("L", (20, 10), 127)

        result = resize_and_pad(source, image_size=32)

        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((16, 16)), (127, 127, 127))

    def test_input_image_is_not_modified(self):
        source = Image.new("RGB", (30, 20), (1, 2, 3))
        original_size = source.size
        original_pixel = source.getpixel((0, 0))

        resize_and_pad(source, image_size=64)

        self.assertEqual(source.size, original_size)
        self.assertEqual(source.getpixel((0, 0)), original_pixel)

    def test_default_size_is_224(self):
        source = Image.new("RGB", (12, 8), (1, 2, 3))

        result = resize_and_pad(source)

        self.assertEqual(result.size, (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))

    def test_rejects_non_image_input(self):
        with self.assertRaises(TypeError):
            resize_and_pad("not an image")

    def test_rejects_invalid_image_size(self):
        source = Image.new("RGB", (10, 10))
        for invalid_size in (0, -1):
            with self.subTest(image_size=invalid_size):
                with self.assertRaises(ValueError):
                    resize_and_pad(source, image_size=invalid_size)

    def test_rejects_non_integer_image_size(self):
        source = Image.new("RGB", (10, 10))
        with self.assertRaises(TypeError):
            resize_and_pad(source, image_size=224.0)

    def test_rejects_invalid_padding_color(self):
        source = Image.new("RGB", (10, 10))
        invalid_colors = ((0, 0), (0, 0, 0, 0), (-1, 0, 0), (0, 0, 256), (0, 0, 1.5))
        for color in invalid_colors:
            with self.subTest(padding_color=color):
                with self.assertRaises(ValueError):
                    resize_and_pad(source, padding_color=color)


if __name__ == "__main__":
    unittest.main()
