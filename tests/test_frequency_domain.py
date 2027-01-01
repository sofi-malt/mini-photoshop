import numpy as np
import pytest

from app.core import frequency_domain as fd


class TestFrequencyDomain:
    def test_dft_idft_roundtrip(self):
        img = np.array(
            [
                [100, 150, 200],
                [50, 75, 100],
                [25, 50, 75],
            ],
            dtype=np.uint8,
        )
        f = fd.dft2d(img, shift=False)
        reconstructed = np.round(fd.idft2d(f, shifted=False)).astype(np.uint8)
        assert np.array_equal(reconstructed, img)

    def test_spectra_shapes(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        assert fd.magnitude_spectrum(img).shape == (32, 32)
        assert fd.phase_spectrum(img).shape == (32, 32)

    def test_ilpf_and_ihpf_complement(self):
        ilpf = fd.ideal_lowpass_filter((16, 16), cutoff=4)
        ihpf = fd.ideal_highpass_filter((16, 16), cutoff=4)
        assert np.allclose(ilpf + ihpf, 1.0)

    def test_bhpf_and_ghpf_filters(self):
        img = np.zeros((32, 32), dtype=np.uint8)
        img[8:24, 8:24] = 200
        bhpf = fd.butterworth_highpass_filter(img.shape, cutoff=5, order=2)
        ghpf = fd.gaussian_highpass_filter(img.shape, cutoff=5)
        assert bhpf[16, 16] == 0.0
        assert ghpf[16, 16] == 0.0
        assert fd.apply_frequency_filter(img, bhpf).shape == img.shape
        assert fd.apply_frequency_filter(img, ghpf).shape == img.shape

    def test_invalid_cutoff(self):
        with pytest.raises(ValueError):
            fd.ideal_lowpass_filter((10, 10), cutoff=0)

    def test_highpass_with_threshold(self):
        img = np.zeros((32, 32), dtype=np.uint8)
        img[8:24, 8:24] = 200
        hp, th = fd.highpass_with_threshold(img, cutoff=50, order=4, threshold=100)
        assert hp.shape == img.shape
        assert th.shape == img.shape
        assert set(np.unique(th)).issubset({0, 255})
