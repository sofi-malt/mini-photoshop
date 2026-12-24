
import cv2
import os
import numpy as np

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_image(file_path):
    """Load and validate an image from disk."""

    if not os.path.isfile(file_path):
        raise FileNotFoundError("Image file does not exist.")

    extension = os.path.splitext(file_path)[1].lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported image format.")

    image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError("Could not read the image.")

    if image.dtype != np.uint8:
        raise ValueError("Only 8-bit images are currently supported.")

    if image.ndim == 2:
        return image

    if image.ndim == 3 and image.shape[2] in (3, 4):
        return image

    raise ValueError("Unsupported image color format.")


def save_image(file_path, image):
    """Save an image to disk."""

    if image is None:
        raise ValueError("No image to save.")

    extension = os.path.splitext(file_path)[1].lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported output format.")

    success = cv2.imwrite(file_path, image)

    if not success:
        raise ValueError("Could not save the image.")

    return True


def convert_to_grayscale(image):
    """Convert a color image to grayscale."""

    if image.ndim == 2:
        return image.copy()

    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_if_too_large(image, max_dimension=1920):
    """Safely downscale an image if its width or height exceeds max_dimension."""

    if image is None:
        raise ValueError("No image provided.")

    if max_dimension <= 0:
        raise ValueError("max_dimension must be positive.")

    height, width = image.shape[:2]
    largest = max(height, width)

    if largest <= max_dimension:
        return image.copy()

    scale = max_dimension / largest
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )
