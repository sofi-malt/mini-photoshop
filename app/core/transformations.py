
import numpy as np


def negative(image, levels=256):
    """Negative transformation: s = L - 1 - r."""
    return (levels - 1 - image).astype(image.dtype)


def log_transform(image, levels=256):
    """Log transformation: s = c * log(1+r)."""
    if levels < 2:
        raise ValueError("Levels must be at least 2.")

    image_float = image.astype(np.float32)
    c = (levels - 1) / np.log(levels)

    result = c * np.log1p(image_float)

    return np.clip(result, 0, levels - 1).astype(image.dtype)


def gamma_transform(image, gamma=1.5, levels=256):
    """Power-law transformation: s = c * r^gamma."""
    if gamma <= 0:
        raise ValueError("Gamma must be positive.")

    normalized = image.astype(np.float32) / (levels - 1)

    result = (levels - 1) * np.power(normalized, gamma)

    return np.clip(result, 0, levels - 1).astype(image.dtype)


def brightness(image, value=30):
    return np.clip(
        image.astype(np.int16) + value, 0, 255
    ).astype(np.uint8)


def contrast(image, factor=1.3):
    result = (image.astype(np.float32) - 127.5) * factor + 127.5
    return np.clip(result, 0, 255).astype(np.uint8)
