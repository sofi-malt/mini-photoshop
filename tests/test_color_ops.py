import numpy as np
import pytest

from app.core.color_ops import (
    adjust_brightness,
    adjust_contrast,
    convert_color_space,
)
from app.core.image_io import resize_if_too_large


class TestColorOps:
    def test_convert_color_spaces(self):
        img = np.full((10, 10, 3), 100, dtype=np.uint8)
        assert convert_color_space(img, "RGB").shape == (10, 10, 3)
        assert convert_color_space(img, "Grayscale").shape == (10, 10)
        assert convert_color_space(img, "HSV").shape == (10, 10, 3)
        assert convert_color_space(img, "LAB").shape == (10, 10, 3)

    def test_invalid_color_space(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            convert_color_space(img, "CMYK")

    def test_adjust_brightness(self):
        img = np.full((5, 5), 100, dtype=np.uint8)
        brighter = adjust_brightness(img, 50)
        darker = adjust_brightness(img, -50)
        assert brighter[0, 0] == 150
        assert darker[0, 0] == 50

    def test_adjust_contrast(self):
        img = np.array([[100, 150]], dtype=np.uint8)
        higher = adjust_contrast(img, 2.0)
        assert higher[0, 0] == 72
        assert higher[0, 1] == 172

    def test_resize_if_too_large(self):
        large = np.zeros((200, 400, 3), dtype=np.uint8)
        resized = resize_if_too_large(large, max_dimension=100)
        assert resized.shape == (50, 100, 3)

        small = np.zeros((50, 80, 3), dtype=np.uint8)
        unchanged = resize_if_too_large(small, max_dimension=100)
        assert unchanged.shape == (50, 80, 3)
