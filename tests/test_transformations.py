import numpy as np
import pytest

from app.core.transformations import (
    gamma_transform,
    log_transform,
    negative,
)


class TestTransformations:
    def test_negative(self):
        img = np.array([[0, 100, 255]], dtype=np.uint8)
        result = negative(img, levels=256)
        assert np.array_equal(result, np.array([[255, 155, 0]], dtype=np.uint8))

    def test_log_transform(self):
        img = np.array([[0, 255]], dtype=np.uint8)
        result = log_transform(img, levels=256)
        assert result[0, 0] == 0
        assert result[0, 1] == 255

    def test_log_transform_invalid_levels(self):
        img = np.zeros((2, 2), dtype=np.uint8)
        with pytest.raises(ValueError):
            log_transform(img, levels=1)

    def test_gamma_transform(self):
        img = np.array([[0, 128, 255]], dtype=np.uint8)
        brighter = gamma_transform(img, gamma=0.5)
        darker = gamma_transform(img, gamma=2.0)
        assert brighter[0, 1] > img[0, 1]
        assert darker[0, 1] < img[0, 1]

    def test_gamma_transform_invalid(self):
        img = np.zeros((2, 2), dtype=np.uint8)
        with pytest.raises(ValueError):
            gamma_transform(img, gamma=0)
