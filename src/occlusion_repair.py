import cv2
import numpy as np


def repair_occlusions(mask, kernel_size=5):
    """
    Repairs small gaps in the predicted road mask using
    Morphological Closing.

    Parameters:
        mask (numpy.ndarray): Binary road mask (0 or 255)
        kernel_size (int): Size of the structuring element

    Returns:
        numpy.ndarray: Repaired binary mask
    """

    # Ensure mask is binary
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Structuring element
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    # Morphological Closing
    repaired_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return repaired_mask