
import unittest
import numpy as np

from app.core import spatial_filters
from app.core.spatial_filters import (
    mean_filter,
    gaussian_filter,
    median_filter,
    correlation,
    convolution,
    validate_kernel
)


class TestSpatialFilters(unittest.TestCase):

    def setUp(self):
        self.image = np.array([
            [10, 20, 30, 40, 50],
            [20, 30, 40, 50, 60],
            [30, 40, 250, 60, 70],
            [40, 50, 60, 70, 80],
            [50, 60, 70, 80, 90]
        ], dtype=np.uint8)

    def test_mean_filter_shape(self):
        result = mean_filter(self.image, 3)
        self.assertEqual(result.shape, self.image.shape)

    def test_gaussian_filter_shape(self):
        result = gaussian_filter(self.image, 3)
        self.assertEqual(result.shape, self.image.shape)

    def test_median_filter_shape(self):
        result = median_filter(self.image, 3)
        self.assertEqual(result.shape, self.image.shape)

    def test_median_reduces_impulse(self):
        result = median_filter(self.image, 3)
        self.assertLess(result[2, 2], self.image[2, 2])

    def test_correlation_shape(self):
        kernel = np.ones((3, 3), dtype=np.float32)
        result = correlation(self.image, kernel)
        self.assertEqual(result.shape, self.image.shape)

    def test_convolution_shape(self):
        kernel = np.array([
            [0, 1, 0],
            [1, 2, 1],
            [0, 1, 0]
        ], dtype=np.float32)
        result = convolution(self.image, kernel)
        self.assertEqual(result.shape, self.image.shape)

    def test_invalid_kernel(self):
        with self.assertRaises(ValueError):
            validate_kernel(4)


    def test_salt_and_pepper_noise(self):
        img = np.full((20, 20), 128, dtype=np.uint8)
        noisy = spatial_filters.add_salt_and_pepper_noise(
            img, salt_prob=0.1, pepper_prob=0.1, seed=42
        )
        assert noisy.shape == img.shape
        assert np.any(noisy == 255)
        assert np.any(noisy == 0)

    def test_sharpen_image(self):
        img = np.full((10, 10), 100, dtype=np.uint8)
        img[4:6, 4:6] = 200
        sharpened = spatial_filters.sharpen_image(img, strength=1.0)
        assert sharpened.shape == img.shape
        assert sharpened.dtype == np.uint8


if __name__ == "__main__":
    unittest.main()
