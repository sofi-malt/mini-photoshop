import numpy as np


def _split_alpha(image):
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _reattach_alpha(base, alpha):
    if alpha is not None:
        return np.concatenate([base, alpha], axis=2)
    return base


def adjust_exposure(image, ev=0.0):
    """Adjust exposure in EV stops: I_out = I_in * 2^ev (preserves alpha on BGRA)."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    ev_clamped = float(np.clip(float(ev), -10.0, 10.0))
    gain = 2.0 ** ev_clamped
    out = np.clip(base.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def adjust_highlights_shadows(image, highlights=0.0, shadows=0.0):
    """Independently adjust highlights (-1..1) and shadows (-1..1)."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    arr = base.astype(np.float32) / 255.0
    lum = np.mean(arr, axis=2, keepdims=True) if arr.ndim == 3 else arr
    shadow_mask = np.clip(1.0 - lum * 2.0, 0.0, 1.0)
    highlight_mask = np.clip((lum - 0.5) * 2.0, 0.0, 1.0)
    arr = arr + float(shadows) * 0.4 * shadow_mask + float(highlights) * 0.4 * highlight_mask
    out = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def adjust_whites_blacks(image, whites=0.0, blacks=0.0):
    """Adjust white-point and black-point (-100..100)."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    black_pt = np.clip(-float(blacks) * 0.5, -50.0, 50.0)
    white_pt = np.clip(255.0 - float(whites) * 0.5, 205.0, 305.0)
    arr = base.astype(np.float32)
    scaled = (arr - black_pt) * (255.0 / max(1.0, white_pt - black_pt))
    out = np.clip(scaled, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def apply_tone_curve(image, points, channel="RGB"):
    """Apply a piecewise-linear tone curve defined by (x, y) control points in [0, 255]."""
    if image is None:
        raise ValueError("No image provided.")
    if not points or len(points) < 2:
        raise ValueError("At least 2 control points are required.")
    pts = sorted(points, key=lambda p: p[0])
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    lut = np.clip(np.interp(np.arange(256, dtype=np.float32), xs, ys), 0, 255).astype(np.uint8)

    base, alpha = _split_alpha(image)
    if base.ndim == 2 or channel.upper() == "RGB":
        return _reattach_alpha(lut[base], alpha)

    out = base.copy()
    ch_map = {"B": 0, "G": 1, "R": 2}
    idx = ch_map.get(channel.upper())
    if idx is None:
        raise ValueError("Channel must be RGB, R, G, or B.")
    out[:, :, idx] = lut[out[:, :, idx]]
    return _reattach_alpha(out, alpha)
