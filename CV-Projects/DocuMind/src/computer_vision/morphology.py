import cv2
import numpy as np

from src.preprocessing.image_preprocessor import validate_image


def erosion(image, kernel_size=(3, 3), iterations=1):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.erode(gray, kernel, iterations=iterations)

    return result


def dilation(image, kernel_size=(3, 3), iterations=1):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.dilate(gray, kernel, iterations=iterations)

    return result


def morphological_opening(image, kernel_size=(3, 3), iterations=1):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=iterations)

    return result


def morphological_closing(image, kernel_size=(3, 3), iterations=1):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    return result


def morphological_gradient(image, kernel_size=(3, 3)):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

    return gradient


def morphological_top_hat(image, kernel_size=(9, 9)):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    return result


def morphological_black_hat(image, kernel_size=(9, 9)):

    validate_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if len(kernel_size) != 2 or any(not isinstance(k, int) or k <= 0 for k in kernel_size):
        raise ValueError("Kernel dimensions must be positive integers.")

    kernel = np.ones(kernel_size, dtype=np.uint8)

    result = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    return result
