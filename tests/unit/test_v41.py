"""Regression checks for V4.1."""

from io import BytesIO

import pytest
from PIL import Image

from food_assistant.v41.inventory import canonical, pixel_hash


def test_orientation():
    """Geometry and EXIF must be resolved before hashing."""
    image = Image.new("RGB", (3, 2))
    exif = image.getexif()
    exif[274] = 6
    buf = BytesIO()
    image.save(buf, "JPEG", exif=exif)
    rgb = canonical(buf.getvalue())
    assert rgb.size == (2, 3) and pixel_hash(rgb) != pixel_hash(image)
    assert pixel_hash(rgb) == pixel_hash(Image.new("RGB", rgb.size))
    with pytest.raises(ValueError):
        pixel_hash(image.convert("L"))
