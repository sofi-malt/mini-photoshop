import numpy as np
import pytest

from app.core import (
    color_adjustments as ca,
    creative_effects as ce,
    detail_and_perspective as dp,
    tone_adjustments as ta,
)


class TestProEditing:
    def _sample_bgr(self):
        img = np.full((30, 30, 3), 120, dtype=np.uint8)
        img[10:20, 10:20] = (50, 150, 200)
        return img

    def test_tone_adjustments(self):
        img = self._sample_bgr()
        assert ta.adjust_exposure(img, 1.0).shape == img.shape
        assert ta.adjust_highlights_shadows(img, 0.3, -0.2).shape == img.shape
        assert ta.adjust_whites_blacks(img, 10, -10).shape == img.shape
        curved = ta.apply_tone_curve(img, [(0, 0), (128, 160), (255, 255)], "RGB")
        assert curved.shape == img.shape

    def test_color_adjustments(self):
        img = self._sample_bgr()
        assert ca.adjust_temperature_tint(img, 20, -10).shape == img.shape
        assert ca.auto_white_balance(img).shape == img.shape
        assert ca.adjust_saturation(img, 1.5).shape == img.shape
        assert ca.adjust_vibrance(img, 0.5).shape == img.shape
        assert ca.adjust_hsl(img, "Blue", 10, 1.2, 5).shape == img.shape

    def test_creative_effects(self):
        img = self._sample_bgr()
        assert ce.apply_vignette(img, 0.5, 0.8, 0.5).shape == img.shape
        assert ce.auto_enhance(img).shape == img.shape
        for name in ce.PRESET_NAMES:
            assert ce.apply_preset(img, name, 0.8).shape == img.shape

    def test_detail_and_perspective(self):
        img = self._sample_bgr()
        assert dp.unsharp_mask(img, 1.5, 1.0, 0).shape == img.shape
        assert dp.reduce_noise(img, 5.0, 5.0).shape == img.shape
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[14:16, 14:16] = 255
        assert dp.spot_heal(img, mask, "telea").shape == img.shape
        warped = dp.perspective_transform(
            img, [(0, 0), (29, 0), (29, 29), (0, 29)], 20, 20
        )
        assert warped.shape == (20, 20, 3)
