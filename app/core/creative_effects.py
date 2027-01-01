import cv2
import numpy as np

from app.core.color_adjustments import adjust_saturation, adjust_temperature_tint, auto_white_balance
from app.core.color_ops import adjust_contrast


def _split_alpha(image):
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _reattach_alpha(bgr, alpha):
    if alpha is not None:
        return np.concatenate([bgr, alpha], axis=2)
    return bgr


def apply_vignette(image, intensity=0.5, radius=0.8, feather=0.5):
    """Apply a smooth radial vignette effect (preserves alpha on BGRA)."""
    if image is None:
        raise ValueError("No image provided.")
    h, w = image.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((x - cx) / max(1.0, cx)) ** 2 + ((y - cy) / max(1.0, cy)) ** 2)
    inner = max(0.05, float(radius) * (1.0 - float(feather) * 0.5))
    mask = 1.0 - float(intensity) * np.clip((dist - inner) / max(0.05, 1.0 - inner + 0.3), 0.0, 1.0)
    base, alpha = _split_alpha(image)
    if base.ndim == 3:
        mask = mask[:, :, np.newaxis]
    out = np.clip(base.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def auto_enhance(image):
    """One-click auto enhance: white balance + CLAHE luminance + gentle saturation."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    base, alpha = _split_alpha(image)
    wb = auto_white_balance(base)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    enhanced = adjust_saturation(enhanced, 1.1)
    return _reattach_alpha(enhanced, alpha)


PRESET_NAMES = [
    "Natural", "Bright", "Soft", "Clear",
    "Vintage", "Warm", "Cool", "Cinematic",
    "Dramatic", "Fade", "Black and White", "Sepia", "Classic",
]


def apply_preset(image, preset_name, intensity=1.0):
    """Apply a named creative or natural preset blended by intensity (0..1)."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    out = base.copy()
    if preset_name == "Natural":
        out = adjust_saturation(adjust_contrast(out, 1.05), 1.05)
    elif preset_name == "Bright":
        out = np.clip(out.astype(np.float32) + 25.0, 0, 255).astype(np.uint8)
    elif preset_name == "Soft":
        out = cv2.GaussianBlur(out, (5, 5), 0)
    elif preset_name == "Clear":
        out = adjust_contrast(out, 1.2)
    elif preset_name == "Vintage":
        out = adjust_temperature_tint(adjust_saturation(out, 0.8), temp=15, tint=-5)
    elif preset_name == "Warm":
        out = adjust_temperature_tint(out, temp=25, tint=0)
    elif preset_name == "Cool":
        out = adjust_temperature_tint(out, temp=-25, tint=0)
    elif preset_name == "Cinematic":
        out = adjust_temperature_tint(adjust_contrast(out, 1.15), temp=-10, tint=5)
    elif preset_name == "Dramatic":
        out = adjust_saturation(adjust_contrast(out, 1.35), 0.85)
    elif preset_name == "Fade":
        out = np.clip(out.astype(np.float32) * 0.85 + 30.0, 0, 255).astype(np.uint8)
    elif preset_name == "Black and White":
        out = adjust_saturation(out, 0.0)
    elif preset_name == "Sepia":
        if out.ndim == 3:
            kernel = np.array([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]])
            out = np.clip(cv2.transform(out, kernel), 0, 255).astype(np.uint8)
    elif preset_name == "Classic":
        out = adjust_contrast(adjust_saturation(out, 0.9), 1.1)
    else:
        raise ValueError(f"Unknown preset '{preset_name}'.")

    blend = float(np.clip(intensity, 0.0, 1.0))
    blended = cv2.addWeighted(out, blend, base, 1.0 - blend, 0)
    return _reattach_alpha(blended, alpha)
