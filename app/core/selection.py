import cv2
import numpy as np


def _validate_shape(shape):
    if shape is None or len(shape) < 2:
        raise ValueError("Invalid image shape.")
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive.")
    return h, w


def rect_selection_mask(shape, x, y, width, height):
    """Create a uint8 binary mask (0/255) for a rectangular selection."""
    h, w = _validate_shape(shape)
    mask = np.zeros((h, w), dtype=np.uint8)
    x1 = max(0, min(w, int(round(x))))
    y1 = max(0, min(h, int(round(y))))
    x2 = max(0, min(w, int(round(x + width))))
    y2 = max(0, min(h, int(round(y + height))))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def ellipse_selection_mask(shape, x, y, width, height):
    """Create a uint8 binary mask (0/255) for an elliptical selection."""
    h, w = _validate_shape(shape)
    mask = np.zeros((h, w), dtype=np.uint8)
    rx = int(round(abs(width) / 2.0))
    ry = int(round(abs(height) / 2.0))
    cx = int(round(x + width / 2.0))
    cy = int(round(y + height / 2.0))
    if rx > 0 and ry > 0:
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def freehand_selection_mask(shape, points):
    """Create a uint8 binary mask (0/255) from freehand polygon points [(x, y), ...]."""
    h, w = _validate_shape(shape)
    mask = np.zeros((h, w), dtype=np.uint8)
    if points is None or len(points) < 3:
        return mask
    pts = np.array([[int(round(px)), int(round(py))] for px, py in points], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def color_selection_mask(image, seed_color, tolerance=30):
    """Select pixels within Euclidean distance `tolerance` of `seed_color`."""
    if image is None:
        raise ValueError("No image provided.")
    tol = max(0.0, float(tolerance))
    arr = image.astype(np.float32)
    if image.ndim == 2:
        ref = float(seed_color[0] if isinstance(seed_color, (tuple, list, np.ndarray)) else seed_color)
        dist = np.abs(arr - ref)
    else:
        channels = image.shape[2]
        base = arr[:, :, :3]
        ref = np.array(seed_color[:3], dtype=np.float32).reshape(1, 1, 3)
        dist = np.linalg.norm(base - ref, axis=2)
        if channels not in (3, 4):
            raise ValueError("Unsupported channel count.")
    return np.where(dist <= tol, 255, 0).astype(np.uint8)


def invert_selection_mask(mask):
    """Invert a binary selection mask."""
    if mask is None:
        raise ValueError("No selection mask provided.")
    return cv2.bitwise_not(mask.astype(np.uint8))


def mask_bounding_box(mask):
    """Return (x, y, width, height) bounding box of non-zero mask pixels, or None."""
    if mask is None or not np.any(mask > 0):
        return None
    ys, xs = np.where(mask > 0)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, x2 - x1 + 1, y2 - y1 + 1)


def move_mask(mask, dx, dy):
    """Translate a selection mask by (dx, dy) pixels."""
    if mask is None:
        raise ValueError("No selection mask provided.")
    h, w = mask.shape[:2]
    matrix = np.float32([[1, 0, float(dx)], [0, 1, float(dy)]])
    return cv2.warpAffine(mask.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def resize_mask(mask, x, y, width, height):
    """Rescale the active region of `mask` to fit the rectangle (x, y, width, height)."""
    if mask is None:
        raise ValueError("No selection mask provided.")
    bbox = mask_bounding_box(mask)
    if bbox is None:
        return mask.copy()
    bx, by, bw, bh = bbox
    h, w = mask.shape[:2]
    tx = max(0, min(w - 1, int(round(x))))
    ty = max(0, min(h - 1, int(round(y))))
    tw = max(1, int(round(width)))
    th = max(1, int(round(height)))
    crop = mask[by:by + bh, bx:bx + bw]
    resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((h, w), dtype=np.uint8)
    x2 = min(w, tx + tw)
    y2 = min(h, ty + th)
    if x2 > tx and y2 > ty:
        out[ty:y2, tx:x2] = resized[:y2 - ty, :x2 - tx]
    return out


def apply_with_mask(original, processed, mask, feather=0):
    """Blend `processed` onto `original` strictly inside `mask`.

    Handles grayscale-to-BGR conversion cleanly when needed.
    If `processed` changed image dimensions, `processed` is returned as-is
    because region masking only applies to spatially aligned results.
    """
    if original is None or processed is None:
        raise ValueError("Both original and processed images are required.")
    if mask is None or not np.any(mask > 0):
        return processed.copy()
    if original.shape[:2] != processed.shape[:2]:
        return processed.copy()

    h, w = original.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    orig_work = original.copy()
    proc_work = processed.copy()

    # Match channel count cleanly
    if orig_work.ndim == 2 and proc_work.ndim == 3:
        orig_work = cv2.cvtColor(orig_work, cv2.COLOR_GRAY2BGR)
    elif orig_work.ndim == 3 and proc_work.ndim == 2:
        if orig_work.shape[2] == 4:
            proc_work = cv2.cvtColor(proc_work, cv2.COLOR_GRAY2BGRA)
        else:
            proc_work = cv2.cvtColor(proc_work, cv2.COLOR_GRAY2BGR)
    elif orig_work.ndim == 3 and proc_work.ndim == 3 and orig_work.shape[2] != proc_work.shape[2]:
        if orig_work.shape[2] == 4 and proc_work.shape[2] == 3:
            alpha = orig_work[:, :, 3:4]
            proc_work = np.concatenate([proc_work, alpha], axis=2)
        elif orig_work.shape[2] == 3 and proc_work.shape[2] == 4:
            proc_work = proc_work[:, :, :3]

    alpha = mask.astype(np.float32) / 255.0
    if feather > 0:
        k = int(feather) * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    if orig_work.ndim == 3:
        alpha = alpha[:, :, np.newaxis]

    blended = orig_work.astype(np.float32) * (1.0 - alpha) + proc_work.astype(np.float32) * alpha
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)
