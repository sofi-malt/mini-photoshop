import cv2
import numpy as np


HSL_HUE_RANGES = {
    "Red": [(0, 15), (165, 180)],
    "Orange": [(10, 25)],
    "Yellow": [(20, 35)],
    "Green": [(35, 85)],
    "Aqua": [(80, 100)],
    "Blue": [(100, 130)],
    "Purple": [(125, 150)],
    "Magenta": [(145, 170)],
}


def _split_alpha(image):
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _reattach_alpha(bgr, alpha):
    if alpha is not None:
        return np.concatenate([bgr, alpha], axis=2)
    return bgr


def adjust_temperature_tint(image, temp=0.0, tint=0.0):
    """Adjust color temperature (-100..100) and tint (-100..100) on BGR/BGRA image."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image.copy()
    bgr, alpha = _split_alpha(image)
    out = bgr.astype(np.float32)
    out[:, :, 2] += float(temp) * 0.6   # Red
    out[:, :, 0] -= float(temp) * 0.6   # Blue
    out[:, :, 1] -= float(tint) * 0.5   # Green (magenta/green)
    return _reattach_alpha(np.clip(out, 0, 255).astype(np.uint8), alpha)


def auto_white_balance(image):
    """Gray-world automatic white balance (preserves alpha on BGRA)."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image.copy()
    bgr, alpha = _split_alpha(image)
    arr = bgr.astype(np.float32)
    means = np.mean(arr, axis=(0, 1))
    avg = float(np.mean(means))
    scale = avg / np.maximum(means, 1.0)
    return _reattach_alpha(np.clip(arr * scale, 0, 255).astype(np.uint8), alpha)


def adjust_saturation(image, factor=1.0):
    """Adjust saturation (0.0 = grayscale, 1.0 = original, >1.0 = more saturated)."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image.copy()
    bgr, alpha = _split_alpha(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(factor), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _reattach_alpha(out, alpha)


def adjust_vibrance(image, strength=0.0):
    """Intelligent vibrance: boosts muted colors more than already-saturated colors."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image.copy()
    bgr, alpha = _split_alpha(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    boost = float(strength) * (1.0 - sat)
    hsv[:, :, 1] = np.clip((sat + boost * sat) * 255.0, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _reattach_alpha(out, alpha)


def adjust_hsl(image, target_color="All", hue_shift=0.0, sat_scale=1.0, lum_shift=0.0):
    """Adjust Hue, Saturation, and Luminance for All or a specific color range."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image.copy()
    bgr, alpha = _split_alpha(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    if target_color == "All" or target_color not in HSL_HUE_RANGES:
        mask = np.ones(hsv.shape[:2], dtype=bool)
    else:
        mask = np.zeros(hsv.shape[:2], dtype=bool)
        for lo, hi in HSL_HUE_RANGES[target_color]:
            mask |= (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi)

    hsv[mask, 0] = (hsv[mask, 0] + float(hue_shift)) % 180.0
    hsv[mask, 1] = np.clip(hsv[mask, 1] * float(sat_scale), 0, 255)
    hsv[mask, 2] = np.clip(hsv[mask, 2] + float(lum_shift), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _reattach_alpha(out, alpha)
