
import unittest
import numpy as np
import os

from app.core.histogram_visualization import (
    plot_histogram,
    plot_normalized_histogram,
    plot_cdf,
    compare_histograms,
    get_histogram_report
)


class TestHistogramVisualization(unittest.TestCase):

    def setUp(self):
        self.image = np.array([
            [0, 50, 100, 150],
            [50, 100, 150, 200],
            [100, 150, 200, 255],
            [150, 200, 255, 255]
        ], dtype=np.uint8)

    def test_histogram_plot(self):
        fig = plot_histogram(self.image)
        self.assertIsNotNone(fig)

    def test_normalized_histogram(self):
        fig = plot_normalized_histogram(self.image)
        self.assertIsNotNone(fig)

    def test_cdf_plot(self):
        fig = plot_cdf(self.image)
        self.assertIsNotNone(fig)

    def test_histogram_comparison(self):
        fig = compare_histograms(self.image, self.image)
        self.assertIsNotNone(fig)

    def test_report(self):
        report = get_histogram_report(self.image)
        self.assertIn("statistics", report)
        self.assertIn("histogram", report)
        self.assertIn("cdf", report)


if __name__ == "__main__":
    unittest.main()
