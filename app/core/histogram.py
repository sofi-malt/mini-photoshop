
import cv2
import numpy as np


def calculate_histogram(image, levels=256):
    """Calculate intensity frequencies."""

    if image is None:
        raise ValueError("No image provided.")

    if levels < 2 or levels > 256:
        raise ValueError("Levels must be between 2 and 256.")

    if image.ndim == 2:
        return np.bincount(
            image.ravel(), minlength=levels
        )[:levels]

    return [
        np.bincount(
            image[:, :, c].ravel(), minlength=levels
        )[:levels]
        for c in range(image.shape[2])
    ]


def normalized_histogram(image):
    """Calculate normalized grayscale histogram."""

    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    hist = calculate_histogram(image)

    return hist / image.size


def cumulative_distribution(image):
    """Calculate cumulative distribution function."""

    return np.cumsum(normalized_histogram(image))


def equalization_table(image):
    """Generate histogram equalization calculation table."""

    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    hist = calculate_histogram(image)
    probability = hist / image.size
    cdf = np.cumsum(probability)

    mapping = np.round(255 * cdf).astype(np.uint8)

    return {
        "intensity": np.arange(256),
        "frequency": hist,
        "probability": probability,
        "cdf": cdf,
        "mapped_intensity": mapping
    }


def equalize_gray(image):
    """Perform histogram equalization on grayscale image."""

    if image.ndim != 2:
        raise ValueError("A grayscale image is required.")

    hist = calculate_histogram(image)
    cdf = np.cumsum(hist).astype(np.float64)

    nonzero = cdf[cdf > 0]

    if len(nonzero) == 0:
        return image.copy()

    cdf_min = nonzero[0]

    if image.size == cdf_min:
        return image.copy()

    mapping = np.round(
        (cdf - cdf_min) * 255 / (image.size - cdf_min)
    )

    mapping = np.clip(mapping, 0, 255).astype(np.uint8)

    return mapping[image]


def equalize_histogram(image):
    """Equalize grayscale or color image luminance."""

    if image.ndim == 2:
        return equalize_gray(image)

    if image.ndim == 3 and image.shape[2] == 3:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

        ycrcb[:, :, 0] = equalize_gray(ycrcb[:, :, 0])

        return cv2.cvtColor(
            ycrcb, cv2.COLOR_YCrCb2BGR
        )

    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4]
        bgr = equalize_histogram(image[:, :, :3])
        return np.concatenate([bgr, alpha], axis=2)

    raise ValueError("Unsupported image format.")


def match_histogram(source, reference):
    """
    Match the histogram of a grayscale source image
    to a grayscale reference image using CDF mapping.
    """

    if source is None or reference is None:
        raise ValueError("Both images are required.")

    if source.ndim != 2 or reference.ndim != 2:
        raise ValueError(
            "Histogram matching currently requires grayscale images."
        )

    if source.dtype != np.uint8 or reference.dtype != np.uint8:
        raise ValueError("Both images must use 8-bit pixels.")

    source_hist = calculate_histogram(source)
    reference_hist = calculate_histogram(reference)

    source_cdf = np.cumsum(source_hist) / source.size
    reference_cdf = np.cumsum(reference_hist) / reference.size

    # Find the closest reference intensity for each
    # cumulative probability in the source image.
    mapping = np.searchsorted(
        reference_cdf,
        source_cdf,
        side="left"
    )

    mapping = np.clip(mapping, 0, 255).astype(np.uint8)

    return mapping[source]


def histogram_statistics(image):
    """Calculate basic grayscale image statistics."""

    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    return {
        "minimum": int(np.min(image)),
        "maximum": int(np.max(image)),
        "mean": round(float(np.mean(image)), 2)
    }
