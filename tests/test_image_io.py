
import unittest
import tempfile
import os
import numpy as np

from app.core.image_io import (
    load_image,
    save_image,
    convert_to_grayscale
)

from app.core.image_properties import get_image_properties


class TestImageIO(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_path = os.path.join(
            self.temp_dir.name, "test_image.png"
        )

        self.image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.image[:, :] = (100, 150, 200)

        save_image(self.image_path, self.image)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_image(self):
        loaded = load_image(self.image_path)
        self.assertEqual(loaded.shape, (100, 200, 3))

    def test_image_properties(self):
        properties = get_image_properties(
            self.image, self.image_path
        )

        self.assertEqual(properties["width"], 200)
        self.assertEqual(properties["height"], 100)
        self.assertEqual(properties["bits_per_pixel"], 24)
        self.assertEqual(properties["gray_levels"], 256)

    def test_grayscale_conversion(self):
        gray = convert_to_grayscale(self.image)

        self.assertEqual(gray.ndim, 2)
        self.assertEqual(gray.shape, (100, 200))

    def test_invalid_file(self):
        with self.assertRaises(FileNotFoundError):
            load_image("missing_image.png")


if __name__ == "__main__":
    unittest.main()
