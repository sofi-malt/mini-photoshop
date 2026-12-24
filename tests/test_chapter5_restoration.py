import numpy as np
import pytest

from app.core import hdr, noise_models, quality_metrics, restoration


class TestChapter5Restoration:
    def test_noise_models_shapes(self):
        img = np.full((20, 20), 120, dtype=np.uint8)
        assert noise_models.add_gaussian_noise(img, seed=1).shape == img.shape
        assert noise_models.add_uniform_noise(img, seed=1).shape == img.shape
        assert noise_models.add_speckle_noise(img, seed=1).shape == img.shape
        assert noise_models.add_salt_and_pepper_noise(img, seed=1).shape == img.shape
        assert (
            noise_models.add_random_valued_impulse_noise(img, seed=1).shape
            == img.shape
        )

    def test_noise_parameter_estimation_and_pdfs(self):
        img = np.full((20, 20), 100, dtype=np.uint8)
        g_params = noise_models.estimate_gaussian_parameters(img)
        assert g_params["mean"] == 100.0
        assert g_params["variance"] == 0.0

        r_params = noise_models.estimate_rayleigh_scale(img)
        assert r_params["sigma_mle"] > 0

        z = np.array([0.0, 1.0, 2.0])
        assert noise_models.gaussian_pdf(z).shape == (3,)
        assert noise_models.rayleigh_pdf(z).shape == (3,)
        assert noise_models.erlang_pdf(z).shape == (3,)
        assert noise_models.exponential_pdf(z).shape == (3,)
        assert noise_models.uniform_pdf(z).shape == (3,)

    def test_restoration_filters(self):
        img = np.full((10, 10), 100, dtype=np.uint8)
        assert restoration.manual_gaussian_blur(img, size=3, sigma=1.0).shape == img.shape
        assert restoration.arithmetic_mean_filter(img, size=3).shape == img.shape
        assert restoration.geometric_mean_filter(img, size=3).shape == img.shape
        assert restoration.harmonic_mean_filter(img, size=3).shape == img.shape
        assert restoration.contraharmonic_mean_filter(img, size=3, q=1.5).shape == img.shape

    def test_hdr_merge(self):
        dark = np.full((16, 16, 3), 40, dtype=np.uint8)
        mid = np.full((16, 16, 3), 120, dtype=np.uint8)
        bright = np.full((16, 16, 3), 220, dtype=np.uint8)
        merged = hdr.merge_exposures_hdr([dark, mid, bright])
        assert merged.shape == dark.shape
        assert merged.dtype == np.uint8

    def test_mse_lecture_example_and_snr(self):
        orig = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
        proc = np.array([[12, 22, 32], [42, 48, 66], [72, 82, 92]], dtype=np.uint8)
        mse = quality_metrics.calculate_mse(orig, proc)
        assert np.isclose(mse, 68.0 / 9.0)
        snr = quality_metrics.calculate_snr(orig, proc)
        assert snr > 0
