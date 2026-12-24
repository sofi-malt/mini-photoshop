
import unittest
import numpy as np

from app.core import histogram


class TestHistogram(unittest.TestCase):

    def setUp(self):
        self.image = np.array([
            [10, 20, 30, 40],
            [10, 20, 30, 40],
            [50, 60, 70, 80],
            [50, 60, 70, 80]
        ], dtype=np.uint8)

        self.reference = np.array([
            [100, 120, 140, 160],
            [100, 120, 140, 160],
            [180, 200, 220, 240],
            [180, 200, 220, 240]
        ], dtype=np.uint8)

    def test_histogram(self):
        result = histogram.calculate_histogram(self.image)
        self.assertEqual(result[10], 2)
        self.assertEqual(result[40], 2)

    def test_normalized_histogram(self):
        result = histogram.normalized_histogram(self.image)
        self.assertAlmostEqual(float(np.sum(result)), 1.0)

    def test_cdf(self):
        result = histogram.cumulative_distribution(self.image)
        self.assertAlmostEqual(float(result[-1]), 1.0)

    def test_equalization(self):
        result = histogram.equalize_gray(self.image)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_histogram_matching(self):
        result = histogram.match_histogram(
            self.image, self.reference
        )
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertLessEqual(int(result.max()), 255)

    def test_statistics(self):
        result = histogram.histogram_statistics(self.image)
        self.assertEqual(result["minimum"], 10)
        self.assertEqual(result["maximum"], 80)

    def test_invalid_matching(self):
        with self.assertRaises(ValueError):
            histogram.match_histogram(
                self.image,
                np.zeros((5, 5, 3), dtype=np.uint8)
            )


if __name__ == "__main__":
    unittest.main()
