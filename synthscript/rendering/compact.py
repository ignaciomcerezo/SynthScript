import cv2
import numpy as np


def compact_crop(crop: np.ndarray) -> np.ndarray:
    """
    Turns an RGBA crop with identical information along the RGB channels
    into a grayscale+alpha channel stack. We save 50% of memory in this process.
    We call this format KA.
    """
    ink = crop[..., 3]
    alpha = crop[..., 3]

    # we stack, then transpose, to assure contiguous memory and that they do not
    # use a view of the previous array, which could produce memory leakage
    return np.stack((ink, alpha), axis=0).transpose(1, 2, 0)


def expand_crop(crop: np.ndarray) -> np.ndarray:
    """
    Turns KA format back into RGBA.
    """

    if crop.ndim == 3 and crop.shape[2] == 2:
        ink = crop[..., 0]
        alpha = crop[..., 1]

        return cv2.merge((ink, ink, ink, alpha))

    return crop
