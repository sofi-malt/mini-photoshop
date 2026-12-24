import numpy as np
import pytest

from app.core import cv_tools


class TestCVTools:
    def _sample_gray(self):
        img = np.zeros((40, 40), dtype=np.uint8)
        img[10:30, 10:30] = 200
        return img

    def _sample_bgr(self):
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        img[10:30, 10:30] = (50, 150, 220)
        return img

    def test_thresholding(self):
        gray = self._sample_gray()
        assert cv_tools.global_threshold(gray, 127).shape == gray.shape
        assert cv_tools.inverse_threshold(gray, 127).shape == gray.shape
        assert cv_tools.otsu_threshold(gray).shape == gray.shape
        assert cv_tools.adaptive_threshold(gray, 11, 2).shape == gray.shape

    def test_adaptive_threshold_invalid(self):
        gray = self._sample_gray()
        with pytest.raises(ValueError):
            cv_tools.adaptive_threshold(gray, block_size=4)

    def test_edge_detection(self):
        gray = self._sample_gray()
        sobel = cv_tools.sobel_edges(gray, ksize=3)
        canny = cv_tools.canny_edges(gray, 50, 150)
        assert sobel.shape == gray.shape
        assert canny.shape == gray.shape
        assert np.any(canny > 0)

    def test_shi_tomasi_corners(self):
        bgr = self._sample_bgr()
        out = cv_tools.shi_tomasi_corners(bgr)
        assert out.shape == bgr.shape

    def test_morphology(self):
        gray = self._sample_gray()
        eroded = cv_tools.erode_image(gray, kernel_size=3)
        dilated = cv_tools.dilate_image(gray, kernel_size=3)
        assert eroded.sum() < gray.sum()
        assert dilated.sum() > gray.sum()

    def test_segmentation_and_contours(self):
        bgr = self._sample_bgr()
        km = cv_tools.kmeans_segmentation(bgr, k=2)
        ws = cv_tools.watershed_segmentation(bgr)
        annotated, count = cv_tools.count_objects_contours(bgr)
        assert km.shape == bgr.shape
        assert ws.shape == bgr.shape
        assert annotated.shape == bgr.shape
        assert count == 1
