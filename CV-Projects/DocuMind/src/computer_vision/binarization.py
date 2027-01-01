import cv2
import numpy as np

from src.preprocessing.image_preprocessor import validate_image


def global_thresholding(image, threshold=127):

    validate_image(image)

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    return binary


def otsu_thresholding(image):

    validate_image(image)

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    threshold_value, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary, threshold_value


def adaptive_mean_thresholding(image, block_size=31, C=10):

    validate_image(image)

    if not isinstance(block_size, int) or block_size <= 1 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd integer greater than 1.")

    if not isinstance(C, (int, float)):
        raise ValueError("C must be numeric.")

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, C
    )

    return binary


def adaptive_gaussian_thresholding(image, block_size=31, C=10):

    validate_image(image)

    if not isinstance(block_size, int) or block_size <= 1 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd integer greater than 1.")

    if not isinstance(C, (int, float)):
        raise ValueError("C must be numeric.")

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
    )

    return binary
