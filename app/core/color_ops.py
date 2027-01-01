import cv2
import numpy as np


def convert_color_space(image, color_space="RGB"):
    """Convert a BGR/Grayscale image to RGB, Grayscale, HSV, or LAB."""

    if image is None:
        raise ValueError("No image provided.")

    target = color_space.strip().upper()

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image

    if target == "RGB":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if target in ("GRAY", "GRAYSCALE"):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if target == "HSV":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if target == "LAB":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    raise ValueError(
        f"Unsupported color space '{color_space}'. "
        "Choose RGB, Grayscale, HSV, or LAB."
    )


def adjust_brightness(image, value=0):
    """Adjust image brightness by adding a constant offset (-255 to 255)."""

    if image is None:
        raise ValueError("No image provided.")

    if not -255 <= value <= 255:
        raise ValueError("Brightness value must be between -255 and 255.")

    if image.ndim == 3 and image.shape[2] == 4:
        bgr = np.clip(image[:, :, :3].astype(np.int16) + int(value), 0, 255).astype(np.uint8)
        return np.concatenate([bgr, image[:, :, 3:4]], axis=2)

    result = image.astype(np.int16) + int(value)
    return np.clip(result, 0, 255).astype(np.uint8)


def adjust_contrast(image, factor=1.0):
    """Adjust image contrast around the midpoint (128) using a scale factor."""

    if image is None:
        raise ValueError("No image provided.")

    if factor < 0.0:
        raise ValueError("Contrast factor must be non-negative.")

    if image.ndim == 3 and image.shape[2] == 4:
        bgr = np.clip(128.0 + float(factor) * (image[:, :, :3].astype(np.float32) - 128.0), 0, 255).astype(np.uint8)
        return np.concatenate([bgr, image[:, :, 3:4]], axis=2)

    result = 128.0 + float(factor) * (image.astype(np.float32) - 128.0)
    return np.clip(result, 0, 255).astype(np.uint8)
