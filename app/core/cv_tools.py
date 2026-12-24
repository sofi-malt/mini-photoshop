import cv2
import numpy as np


def _ensure_grayscale(image):
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _ensure_bgr(image):
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def global_threshold(image, thresh=127, max_val=255):
    """Apply global binary thresholding."""
    gray = _ensure_grayscale(image)
    _, result = cv2.threshold(gray, int(thresh), int(max_val), cv2.THRESH_BINARY)
    return result


def inverse_threshold(image, thresh=127, max_val=255):
    """Apply inverse binary thresholding."""
    gray = _ensure_grayscale(image)
    _, result = cv2.threshold(
        gray, int(thresh), int(max_val), cv2.THRESH_BINARY_INV
    )
    return result


def otsu_threshold(image):
    """Apply Otsu's automatic thresholding."""
    gray = _ensure_grayscale(image)
    _, result = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return result


def adaptive_threshold(image, block_size=11, c=2):
    """Apply adaptive Gaussian thresholding."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3.")
    gray = _ensure_grayscale(image)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        int(block_size),
        int(c),
    )


def sobel_edges(image, ksize=3):
    """Detect edges using Sobel gradient magnitude."""
    if ksize not in (1, 3, 5, 7):
        raise ValueError("ksize must be 1, 3, 5, or 7.")
    gray = _ensure_grayscale(image)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(mag, 0, 255).astype(np.uint8)


def canny_edges(image, low_threshold=50, high_threshold=150):
    """Detect edges using the Canny edge detector."""
    gray = _ensure_grayscale(image)
    return cv2.Canny(gray, int(low_threshold), int(high_threshold))


def shi_tomasi_corners(image, max_corners=50, quality_level=0.01, min_distance=10):
    """Detect Shi-Tomasi corners and draw them on a copy of the image."""
    gray = _ensure_grayscale(image)
    vis = _ensure_bgr(image)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(max_corners),
        qualityLevel=float(quality_level),
        minDistance=float(min_distance),
    )
    if corners is not None:
        for corner in corners:
            x, y = np.int32(corner.ravel())
            cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 0), -1)
    return vis


def erode_image(image, kernel_size=3, iterations=1):
    """Apply morphological erosion."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(image, kernel, iterations=int(iterations))


def dilate_image(image, kernel_size=3, iterations=1):
    """Apply morphological dilation."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(image, kernel, iterations=int(iterations))


def kmeans_segmentation(image, k=3):
    """Segment an image into k color clusters using K-means."""
    if k < 2:
        raise ValueError("k must be at least 2.")
    bgr = _ensure_bgr(image)
    pixel_values = bgr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixel_values, int(k), None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
    )
    centers = np.uint8(centers)
    segmented = centers[labels.flatten()]
    return segmented.reshape(bgr.shape)


def watershed_segmentation(image):
    """Segment foreground objects using Otsu + distance transform + Watershed."""
    bgr = _ensure_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        dist_transform, 0.5 * dist_transform.max(), 255, 0
    )
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(bgr, markers)
    result = bgr.copy()
    result[markers == -1] = [0, 0, 255]
    return result


def count_objects_contours(image):
    """Count objects using Otsu thresholding and external contours.

    Returns (annotated_image, count).
    """
    gray = _ensure_grayscale(image)
    vis = _ensure_bgr(image)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    return vis, len(contours)
