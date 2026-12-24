import numpy as np


def gaussian_kernel_2d(size=3, sigma=1.0):
    """Generate a normalized 2D Gaussian kernel."""
    if size < 3 or size % 2 == 0:
        raise ValueError("Kernel size must be an odd integer >= 3.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    k = size // 2
    coords = np.arange(-k, k + 1, dtype=np.float64)
    x, y = np.meshgrid(coords, coords)
    kernel = (1.0 / (2.0 * np.pi * sigma ** 2)) * np.exp(
        -(x ** 2 + y ** 2) / (2.0 * sigma ** 2)
    )
    return kernel / np.sum(kernel)


def manual_gaussian_blur(image, size=3, sigma=1.0):
    """Manual NumPy 2D Gaussian blur with zero padding."""
    if image is None:
        raise ValueError("No image provided.")
    kernel = gaussian_kernel_2d(size, sigma)
    pad = size // 2

    def _blur_2d(channel):
        padded = np.pad(channel.astype(np.float64), pad, mode="constant", constant_values=0)
        h, w = channel.shape
        out = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                out[i, j] = np.sum(padded[i : i + size, j : j + size] * kernel)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return _blur_2d(image)
    channels = [_blur_2d(image[:, :, c]) for c in range(image.shape[2])]
    return np.stack(channels, axis=2)


def _apply_neighborhood_filter(image, size, func):
    if image is None:
        raise ValueError("No image provided.")
    if size < 3 or size % 2 == 0:
        raise ValueError("Filter size must be an odd integer >= 3.")
    pad = size // 2

    def _filter_2d(channel):
        padded = np.pad(channel.astype(np.float64), pad, mode="edge")
        h, w = channel.shape
        out = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                out[i, j] = func(padded[i : i + size, j : j + size])
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return _filter_2d(image)
    channels = [_filter_2d(image[:, :, c]) for c in range(image.shape[2])]
    return np.stack(channels, axis=2)


def arithmetic_mean_filter(image, size=3):
    """Arithmetic mean filter."""
    return _apply_neighborhood_filter(image, size, np.mean)


def geometric_mean_filter(image, size=3):
    """Geometric mean filter: (prod(I(k,l)))^(1/mn)."""
    def _gmean(patch):
        if np.any(patch <= 0):
            return 0.0
        return float(np.exp(np.mean(np.log(patch))))

    return _apply_neighborhood_filter(image, size, _gmean)


def harmonic_mean_filter(image, size=3):
    """Harmonic mean filter: mn / sum(1 / I(k,l))."""
    def _hmean(patch):
        if np.any(patch == 0):
            return 0.0
        return float(patch.size / np.sum(1.0 / patch))

    return _apply_neighborhood_filter(image, size, _hmean)


def contraharmonic_mean_filter(image, size=3, q=1.5):
    """Contraharmonic mean filter: sum(I^(Q+1)) / sum(I^Q).

    Q > 0 eliminates pepper noise; Q < 0 eliminates salt noise.
    """
    def _chmean(patch):
        with np.errstate(divide="ignore", invalid="ignore"):
            if q < 0 and np.any(patch == 0):
                return 0.0
            num = np.sum(np.power(patch, q + 1.0))
            den = np.sum(np.power(patch, q))
            if den == 0:
                return 0.0
            return float(num / den)

    return _apply_neighborhood_filter(image, size, _chmean)
