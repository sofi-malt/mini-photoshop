
import cv2
import numpy as np


def validate_kernel(size):
    if size < 3 or size % 2 == 0:
        raise ValueError("Kernel size must be odd and at least 3.")


def get_border(mode):
    if mode == "zero":
        return cv2.BORDER_CONSTANT

    if mode == "replicate":
        return cv2.BORDER_REPLICATE

    raise ValueError("Unknown padding mode.")


def mean_filter(image, size=3, border="replicate"):
    validate_kernel(size)

    return cv2.blur(
        image,
        (size, size),
        borderType=get_border(border)
    )


def gaussian_filter(image, size=3, border="replicate"):
    validate_kernel(size)

    return cv2.GaussianBlur(
        image,
        (size, size),
        sigmaX=0,
        borderType=get_border(border)
    )


def median_filter(image, size=3, border="replicate"):
    validate_kernel(size)

    pad = size // 2
    border_type = get_border(border)

    if image.ndim == 2:
        padded = cv2.copyMakeBorder(
            image, pad, pad, pad, pad,
            border_type, value=0
        )
        result = cv2.medianBlur(padded, size)
        return result[pad:-pad, pad:-pad]

    channels = []

    for channel in cv2.split(image):
        padded = cv2.copyMakeBorder(
            channel, pad, pad, pad, pad,
            border_type, value=0
        )
        filtered = cv2.medianBlur(padded, size)
        channels.append(filtered[pad:-pad, pad:-pad])

    return cv2.merge(channels)


def correlation(image, kernel, border="replicate"):
    kernel = np.asarray(kernel, dtype=np.float32)

    if kernel.ndim != 2:
        raise ValueError("Kernel must be a 2D matrix.")

    return cv2.filter2D(
        image,
        cv2.CV_32F,
        kernel,
        borderType=get_border(border)
    )


def convolution(image, kernel, border="replicate"):
    kernel = np.asarray(kernel, dtype=np.float32)

    rotated_kernel = np.flip(kernel, axis=(0, 1))

    return correlation(image, rotated_kernel, border)


def add_salt_and_pepper_noise(
    image, salt_prob=0.02, pepper_prob=0.02, seed=None
):
    """Add salt-and-pepper (impulse) noise to an image."""

    if image is None:
        raise ValueError("No image provided.")

    if not (0.0 <= salt_prob <= 1.0 and 0.0 <= pepper_prob <= 1.0):
        raise ValueError("Noise probabilities must be between 0.0 and 1.0.")

    if salt_prob + pepper_prob > 1.0:
        raise ValueError("Sum of salt and pepper probabilities must be <= 1.0.")

    rng = np.random.default_rng(seed)
    noisy = image.copy()
    probs = rng.random(image.shape[:2])

    if noisy.ndim == 3 and noisy.shape[2] == 4:
        noisy[probs < salt_prob, :3] = 255
        noisy[(probs >= salt_prob) & (probs < salt_prob + pepper_prob), :3] = 0
    else:
        noisy[probs < salt_prob] = 255
        noisy[(probs >= salt_prob) & (probs < salt_prob + pepper_prob)] = 0

    return noisy


def sharpen_image(image, strength=1.0):
    """Sharpen an image using a Laplacian-based sharpening kernel (preserves alpha on BGRA)."""

    if image is None:
        raise ValueError("No image provided.")

    if strength < 0.0:
        raise ValueError("Strength must be non-negative.")

    kernel = np.array(
        [
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0],
        ],
        dtype=np.float32,
    )
    if image.ndim == 3 and image.shape[2] == 4:
        base = image[:, :, :3].astype(np.float32)
        laplacian = cv2.filter2D(base, cv2.CV_32F, kernel)
        sharpened = np.clip(base + float(strength) * laplacian, 0, 255).astype(np.uint8)
        return np.concatenate([sharpened, image[:, :, 3:4]], axis=2)

    laplacian = cv2.filter2D(image.astype(np.float32), cv2.CV_32F, kernel)
    sharpened = image.astype(np.float32) + float(strength) * laplacian
    return np.clip(sharpened, 0, 255).astype(np.uint8)
