
import cv2
import numpy as np


def resize_image(image, width, height, method="bilinear"):
    """Resize an image using a selected interpolation method."""

    if image is None:
        raise ValueError("No image provided.")

    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive.")

    methods = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC
    }

    if method not in methods:
        raise ValueError("Choose nearest, bilinear, or bicubic.")

    return cv2.resize(
        image,
        (width, height),
        interpolation=methods[method]
    )


def reduce_sampling(image, factor=2):
    """Reduce spatial sampling by keeping every nth pixel."""

    if image is None:
        raise ValueError("No image provided.")

    if factor < 2:
        raise ValueError("Sampling factor must be at least 2.")

    return image[::factor, ::factor].copy()


def quantize_image(image, levels=4):
    """Reduce the number of intensity levels (preserves alpha on BGRA)."""

    if image is None:
        raise ValueError("No image provided.")

    if levels < 2 or levels > 256:
        raise ValueError("Levels must be between 2 and 256.")

    step = 255 / (levels - 1)
    if image.ndim == 3 and image.shape[2] == 4:
        base = image[:, :, :3].astype(np.float32)
        result = np.clip(np.round(base / step) * step, 0, 255).astype(np.uint8)
        return np.concatenate([result, image[:, :, 3:4]], axis=2)

    image_float = image.astype(np.float32)
    result = np.round(image_float / step) * step
    return np.clip(result, 0, 255).astype(np.uint8)


def rotate_image(image, angle=90):
    """Rotate an image by an angle in degrees."""

    if image is None:
        raise ValueError("No image provided.")

    if angle % 360 == 0:
        return image.copy()

    height, width = image.shape[:2]

    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]

    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def flip_image(image, direction="horizontal"):
    """Flip an image horizontally, vertically, or both."""

    if image is None:
        raise ValueError("No image provided.")

    directions = {
        "horizontal": 1,
        "vertical": 0,
        "both": -1
    }

    if direction not in directions:
        raise ValueError("Invalid flip direction.")

    return cv2.flip(image, directions[direction])


def crop_image(image, x, y, width, height):
    """Crop an image using x, y, width, and height."""

    if image is None:
        raise ValueError("No image provided.")

    image_height, image_width = image.shape[:2]

    if x < 0 or y < 0:
        raise ValueError("Crop coordinates cannot be negative.")

    if width <= 0 or height <= 0:
        raise ValueError("Crop dimensions must be positive.")

    if x + width > image_width:
        raise ValueError("Crop exceeds image width.")

    if y + height > image_height:
        raise ValueError("Crop exceeds image height.")

    return image[y:y + height, x:x + width].copy()
