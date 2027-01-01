import cv2
import numpy as np


def _split_alpha(image):
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3:4]
    return image, None


def _reattach_alpha(base, alpha):
    if alpha is not None:
        return np.concatenate([base, alpha], axis=2)
    return base


def unsharp_mask(image, amount=1.0, radius=1.0, threshold=0):
    """Sharpen an image using unsharp masking (preserves alpha on BGRA)."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    sigma = max(0.1, float(radius))
    blurred = cv2.GaussianBlur(base, (0, 0), sigma)
    diff = base.astype(np.float32) - blurred.astype(np.float32)
    if threshold > 0:
        mask = np.abs(diff) >= float(threshold)
        diff = diff * mask
    sharpened = base.astype(np.float32) + float(amount) * diff
    out = np.clip(sharpened, 0, 255).astype(np.uint8)
    return _reattach_alpha(out, alpha)


def reduce_noise(image, luminance_strength=10.0, color_strength=10.0):
    """Reduce luminance and color noise using Non-Local Means denoising."""
    if image is None:
        raise ValueError("No image provided.")
    base, alpha = _split_alpha(image)
    if base.ndim == 2:
        out = cv2.fastNlMeansDenoising(
            base, None, h=float(luminance_strength), templateWindowSize=7, searchWindowSize=21
        )
        return out
    out = cv2.fastNlMeansDenoisingColored(
        base,
        None,
        h=float(luminance_strength),
        hColor=float(color_strength),
        templateWindowSize=7,
        searchWindowSize=21,
    )
    return _reattach_alpha(out, alpha)


def spot_heal(image, mask, method="telea", radius=3):
    """Inpaint/heal masked regions using OpenCV TELEA or NS (supports 1/3/4-ch)."""
    if image is None or mask is None:
        raise ValueError("Image and mask are required.")
    base, alpha = _split_alpha(image)
    flag = cv2.INPAINT_TELEA if method.lower() == "telea" else cv2.INPAINT_NS
    out = cv2.inpaint(base, mask.astype(np.uint8), max(1, int(radius)), flag)
    return _reattach_alpha(out, alpha)


def perspective_transform(image, src_points, width, height):
    """Apply 4-corner perspective correction using cv2.getPerspectiveTransform."""
    if image is None:
        raise ValueError("No image provided.")
    if len(src_points) != 4:
        raise ValueError("Exactly 4 source points are required.")
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (int(width), int(height)))
