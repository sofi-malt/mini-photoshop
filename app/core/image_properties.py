
import os
import numpy as np


def get_image_properties(image, file_path=None):
    """Calculate important image properties."""

    if image is None:
        raise ValueError("No image provided.")

    if image.dtype != np.uint8:
        raise ValueError("Only 8-bit images are supported.")

    height, width = image.shape[:2]

    if image.ndim == 2:
        channels = 1
        color_mode = "Grayscale"
    elif image.shape[2] == 3:
        channels = 3
        color_mode = "BGR Color"
    elif image.shape[2] == 4:
        channels = 4
        color_mode = "BGRA Color"
    else:
        raise ValueError("Unsupported image format.")

    bits_per_pixel = channels * 8
    gray_levels = 2 ** 8

    if file_path and os.path.isfile(file_path):
        file_size = os.path.getsize(file_path)
    else:
        file_size = image.nbytes

    return {
        "width": width,
        "height": height,
        "dimensions": f"{width} x {height}",
        "channels": channels,
        "color_mode": color_mode,
        "bits_per_pixel": bits_per_pixel,
        "gray_levels": gray_levels,
        "file_size_bytes": file_size,
        "file_size_kb": round(file_size / 1024, 2)
    }
