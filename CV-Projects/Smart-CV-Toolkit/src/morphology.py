import cv2
import numpy as np


def create_kernel(kernel_size=3, shape="rectangle"):

    if kernel_size <= 0:
        raise ValueError("Kernel size must be positive.")

    if shape == "rectangle":
        kernel_shape = cv2.MORPH_RECT

    elif shape == "cross":
        kernel_shape = cv2.MORPH_CROSS

    elif shape == "ellipse":
        kernel_shape = cv2.MORPH_ELLIPSE

    else:
        raise ValueError("Unsupported kernel shape.")

    kernel = cv2.getStructuringElement(kernel_shape, (kernel_size, kernel_size))

    return kernel


def apply_erosion(image, kernel_size=3, iterations=1):

    if image is None:
        raise ValueError("Input image cannot be None.")

    kernel = create_kernel(kernel_size)

    eroded_image = cv2.erode(image, kernel, iterations=iterations)

    return eroded_image


def apply_dilation(image, kernel_size=3, iterations=1):

    if image is None:
        raise ValueError("Input image cannot be None.")

    kernel = create_kernel(kernel_size)

    dilated_image = cv2.dilate(image, kernel, iterations=iterations)

    return dilated_image


def apply_opening(image, kernel_size=3, iterations=1):

    if image is None:
        raise ValueError("Input image cannot be None")

    kernel = create_kernel(kernel_size)

    opened_image = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=iterations)

    return opened_image


def apply_closing(image, kernel_size=3, iterations=1):

    if image is None:
        raise ValueError("Input image cannot be None")

    kernel = create_kernel(kernel_size)

    closed_image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    return closed_image
