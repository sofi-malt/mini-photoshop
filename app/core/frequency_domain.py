import cv2
import numpy as np


def _ensure_grayscale_float(image):
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float32)


def dft2d(image, shift=True):
    """Compute the 2D Discrete Fourier Transform of an image."""
    gray = _ensure_grayscale_float(image)
    f = np.fft.fft2(gray)
    return np.fft.fftshift(f) if shift else f


def idft2d(freq_domain, shifted=True):
    """Compute the 2D Inverse Discrete Fourier Transform."""
    if freq_domain is None:
        raise ValueError("No frequency-domain data provided.")
    f = np.fft.ifftshift(freq_domain) if shifted else freq_domain
    return np.fft.ifft2(f).real


def magnitude_spectrum(image):
    """Compute the centered log-scaled magnitude spectrum for visualization."""
    f_shift = dft2d(image, shift=True)
    mag = np.log1p(np.abs(f_shift))
    max_val = mag.max()
    if max_val > 0:
        mag = (mag / max_val) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)


def phase_spectrum(image):
    """Compute the centered phase spectrum normalized to [0, 255]."""
    f_shift = dft2d(image, shift=True)
    phase = np.angle(f_shift)
    norm = ((phase + np.pi) / (2.0 * np.pi)) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def euclidean_distance_matrix(shape):
    """Compute D(u, v) = sqrt((u - u0)^2 + (v - v0)^2) from the center."""
    rows, cols = shape[:2]
    u0, v0 = rows // 2, cols // 2
    u = np.arange(rows)[:, np.newaxis]
    v = np.arange(cols)[np.newaxis, :]
    return np.sqrt((u - u0) ** 2 + (v - v0) ** 2)


def ideal_lowpass_filter(shape, cutoff):
    """Ideal Low-Pass Filter (ILPF): H(u,v) = 1 if D(u,v) <= D0 else 0."""
    if cutoff <= 0:
        raise ValueError("Cutoff frequency D0 must be positive.")
    d = euclidean_distance_matrix(shape)
    return (d <= cutoff).astype(np.float32)


def ideal_highpass_filter(shape, cutoff):
    """Ideal High-Pass Filter (IHPF): H(u,v) = 1 - ILPF(u,v)."""
    return 1.0 - ideal_lowpass_filter(shape, cutoff)


def butterworth_highpass_filter(shape, cutoff, order=2):
    """Butterworth High-Pass Filter (BHPF): 1 / (1 + (D0 / D(u,v))^(2n))."""
    if cutoff <= 0:
        raise ValueError("Cutoff frequency D0 must be positive.")
    if order < 1:
        raise ValueError("Filter order n must be at least 1.")
    d = euclidean_distance_matrix(shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(d == 0, np.inf, cutoff / d)
        h = 1.0 / (1.0 + np.power(ratio, 2 * int(order)))
    h[d == 0] = 0.0
    return h.astype(np.float32)


def gaussian_highpass_filter(shape, cutoff):
    """Gaussian High-Pass Filter (GHPF): 1 - exp(-D(u,v)^2 / (2 * D0^2))."""
    if cutoff <= 0:
        raise ValueError("Cutoff frequency D0 must be positive.")
    d = euclidean_distance_matrix(shape)
    h = 1.0 - np.exp(-(d ** 2) / (2.0 * (cutoff ** 2)))
    return h.astype(np.float32)


def apply_frequency_filter(image, filter_mask):
    """Apply a centered frequency-domain filter mask and reconstruct uint8 image."""
    f_shift = dft2d(image, shift=True)
    if f_shift.shape != filter_mask.shape[:2]:
        raise ValueError("Filter mask shape must match image spatial dimensions.")
    filtered_shift = f_shift * filter_mask
    reconstructed = idft2d(filtered_shift, shifted=True)
    return np.clip(np.round(reconstructed), 0, 255).astype(np.uint8)


def highpass_with_threshold(image, cutoff=50, order=4, threshold=127):
    """Apply Butterworth High-Pass Filter (default order=4, D0=50) + thresholding."""
    mask = butterworth_highpass_filter(image.shape, cutoff=cutoff, order=order)
    hp_image = apply_frequency_filter(image, mask)
    _, thresh_image = cv2.threshold(
        hp_image, int(threshold), 255, cv2.THRESH_BINARY
    )
    return hp_image, thresh_image
