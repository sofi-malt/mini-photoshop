
import unittest
import numpy as np

from app.core import geometric


class TestGeometricOperations(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.image[20:80, 50:150] = 255

    def test_nearest_resize(self):
        result = geometric.resize_image(
            self.image, 100, 50, "nearest"
        )
        self.assertEqual(result.shape, (50, 100, 3))

    def test_bilinear_resize(self):
        result = geometric.resize_image(
            self.image, 100, 50, "bilinear"
        )
        self.assertEqual(result.shape, (50, 100, 3))

    def test_bicubic_resize(self):
        result = geometric.resize_image(
            self.image, 100, 50, "bicubic"
        )
        self.assertEqual(result.shape, (50, 100, 3))

    def test_sampling(self):
        result = geometric.reduce_sampling(self.image, 2)
        self.assertEqual(result.shape, (50, 100, 3))

    def test_quantization(self):
        result = geometric.quantize_image(self.image, 4)
        unique_values = np.unique(result)
        self.assertLessEqual(len(unique_values), 4)

    def test_rotation(self):
        result = geometric.rotate_image(self.image, 90)
        self.assertEqual(result.shape, (200, 100, 3))

    def test_horizontal_flip(self):
        result = geometric.flip_image(self.image, "horizontal")
        self.assertEqual(result.shape, self.image.shape)

    def test_vertical_flip(self):
        result = geometric.flip_image(self.image, "vertical")
        self.assertEqual(result.shape, self.image.shape)

    def test_crop(self):
        result = geometric.crop_image(
            self.image, 10, 10, 50, 40
        )
        self.assertEqual(result.shape, (40, 50, 3))

    def test_invalid_crop(self):
        with self.assertRaises(ValueError):
            geometric.crop_image(
                self.image, 190, 90, 50, 50
            )


if __name__ == "__main__":
    unittest.main()
