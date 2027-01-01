import numpy as np


def _split_alpha(image):
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _reattach_alpha(base, alpha):
    if alpha is not None:
        return np.concatenate([base, alpha], axis=2)
    return base


def negative(image, levels=256):
    """Negative transformation: s = L - 1 - r (preserves alpha on BGRA)."""
    base, alpha = _split_alpha(image)
    out = (levels - 1 - base).astype(image.dtype)
    return _reattach_alpha(out, alpha)


def log_transform(image, levels=256):
    """Log transformation: s = c * log(1+r) (preserves alpha on BGRA)."""
    if levels < 2:
        raise ValueError("Levels must be at least 2.")

    base, alpha = _split_alpha(image)
    image_float = base.astype(np.float32)
    c = (levels - 1) / np.log(levels)

    result = c * np.log1p(image_float)
    out = np.clip(result, 0, levels - 1).astype(image.dtype)
    return _reattach_alpha(out, alpha)


def gamma_transform(image, gamma=1.5, levels=256):
    """Power-law transformation: s = c * r^gamma (preserves alpha on BGRA)."""
    if gamma <= 0:
        raise ValueError("Gamma must be positive.")

    base, alpha = _split_alpha(image)
    normalized = base.astype(np.float32) / (levels - 1)

    result = (levels - 1) * np.power(normalized, gamma)
    out = np.clip(result, 0, levels - 1).astype(image.dtype)
    return _reattach_alpha(out, alpha)


def brightness(image, value=30):
    base, alpha = _split_alpha(image)
    out = np.clip(
        base.astype(np.int16) + value, 0, 255
    ).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def contrast(image, factor=1.3):
    base, alpha = _split_alpha(image)
    result = (base.astype(np.float32) - 127.5) * factor + 127.5
    out = np.clip(result, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)
