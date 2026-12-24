import cv2
import numpy as np


def merge_exposures_hdr(images, gamma=1.0):
    """Merge bracketed exposure images using Mertens exposure fusion + tone mapping."""
    if not images or len(images) < 2:
        raise ValueError("Provide at least 2 bracketed exposure images.")

    bgr_images = []
    base_shape = images[0].shape[:2]
    for img in images:
        if img.shape[:2] != base_shape:
            raise ValueError("All exposure images must have the same dimensions.")
        if img.ndim == 2:
            bgr_images.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        elif img.shape[2] == 4:
            bgr_images.append(cv2.cvtColor(img, cv2.COLOR_BGRA2BGR))
        else:
            bgr_images.append(img)

    merge_mertens = cv2.createMergeMertens()
    fusion = merge_mertens.process(bgr_images)
    fusion = np.clip(fusion, 0.0, 1.0)
    if gamma != 1.0 and gamma > 0:
        fusion = np.power(fusion, 1.0 / float(gamma))
    return np.clip(fusion * 255.0, 0, 255).astype(np.uint8)
