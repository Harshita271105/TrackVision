"""Aspect-ratio-preserving image preprocessing for embedding models."""

from __future__ import annotations

from PIL import Image


# Approximately ImageNet RGB mean * 255. After standard ImageNet
# normalization, this padding is close to zero in each channel.
DEFAULT_PADDING_COLOR = (124, 116, 104)
DEFAULT_IMAGE_SIZE = 224


def resize_and_pad(
    image: Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
    padding_color: tuple[int, int, int] = DEFAULT_PADDING_COLOR,
) -> Image.Image:
    """Resize an image proportionally and center-pad it to a square.

    The complete source image remains visible: this function never crops.
    The returned image is a new RGB image and the input is not modified.

    Args:
        image: Source PIL image. It should already have the desired EXIF
            orientation applied by the image-loading layer.
        image_size: Width and height of the square output in pixels.
        padding_color: RGB color used for the letterbox padding. The default
            approximates the ImageNet mean used by DINOv2's image processor.

    Returns:
        A new RGB image with dimensions ``(image_size, image_size)``.

    Raises:
        TypeError: If ``image`` is not a PIL image or ``image_size`` is not
            an integer.
        ValueError: If the image size or padding color is invalid.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image instance")

    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise TypeError("image_size must be an integer")
    if image_size <= 0:
        raise ValueError("image_size must be greater than zero")

    if (
        not isinstance(padding_color, tuple)
        or len(padding_color) != 3
        or any(
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or channel < 0
            or channel > 255
            for channel in padding_color
        )
    ):
        raise ValueError("padding_color must be a tuple of three integers in [0, 255]")

    source = image.convert("RGB")
    width, height = source.size
    if width <= 0 or height <= 0:
        raise ValueError("image must have positive width and height")

    scale = image_size / max(width, height)
    resized_width = max(1, min(image_size, round(width * scale)))
    resized_height = max(1, min(image_size, round(height * scale)))

    resized = source.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BICUBIC,
    )

    canvas = Image.new("RGB", (image_size, image_size), color=padding_color)
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas.paste(resized, (left, top))
    return canvas
