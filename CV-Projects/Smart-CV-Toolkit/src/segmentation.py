import cv2
import numpy as np


def create_binary_mask(image, threshold_value=127):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    return mask


def create_inverse_mask(image, threshold_value=127):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
    return mask


def convert_to_hsv(image):
    if image is None:
        raise ValueError("Input image cannot be None.")
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return hsv_image


def create_color_mask(image, lower_bound, upper_bound):
    hsv_image = convert_to_hsv(image)
    lower_bound = np.array(lower_bound)
    upper_bound = np.array(upper_bound)
    if np.any(lower_bound > upper_bound):
        raise ValueError("Lower HSV values cannot exceed upper HSV values.")
    mask = cv2.inRange(hsv_image, lower_bound, upper_bound)
    return mask


def apply_mask(image, mask):
    if image is None or mask is None:
        raise ValueError("Image and mask cannot be none.")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask dimensions must match.")
    result = cv2.bitwise_and(image, image, mask=mask)
    return result


def create_mask_overlay(image, mask, color=(0, 255, 0), alpha=0.5):
    if image is None or mask is None:
        raise ValueError("Image and mask cannot be None.")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask dimensions must match.")
    overlay = image.copy()
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    return overlay


def extract_roi(image, x, y, width, height):
    if image is None:
        raise ValueError("Input image cannot be None.")
    image_height, image_width = image.shape[:2]
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("Invalid ROI coordinates or dimensions.")
    if x + width > image_width or y + height > image_height:
        raise ValueError("ROI exceeds image boundaries.")
    roi = image[y : y + height, x : x + width]
    return roi


def apply_watershed(image):
    if image is None:
        raise ValueError("Input image cannot be None.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def get_sure_background(binary_image, kernel_size=3, iterations=3):

    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    sure_background = cv2.dilate(binary_image, kernel, iterations=iterations)

    return sure_background


def get_sure_foreground(binary_image, threshold_ratio=0.7):

    distance = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)

    _, sure_foreground = cv2.threshold(
        distance, threshold_ratio * distance.max(), 255, cv2.THRESH_BINARY
    )

    sure_foreground = np.uint8(sure_foreground)

    return sure_foreground


def get_unknown_region(sure_background, sure_foreground):

    unknown = cv2.subtract(sure_background, sure_foreground)

    return unknown


def create_foreground_markers(sure_foreground):

    _, markers = cv2.connectedComponents(sure_foreground)

    return markers


def prepare_watershed_markers(markers, unknown):

    markers = markers + 1

    markers[unknown == 255] = 0

    return markers


def run_watershed(image, markers):

    markers = cv2.watershed(image.copy(), markers)

    result = image.copy()

    result[markers == -1] = [0, 0, 255]

    return result, markers


def segment_watershed(image):

    if image is None:
        raise ValueError("Input image cannot be None")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel BGR image")

    binary = apply_watershed(image)

    sure_background = get_sure_background(binary)

    sure_foreground = get_sure_foreground(binary)

    unknown = get_unknown_region(sure_background, sure_foreground)

    markers = create_foreground_markers(sure_foreground)

    markers = prepare_watershed_markers(markers, unknown)

    result, markers = run_watershed(image, markers)

    return result, markers


def visualize_watershed_markers(markers):

    visualization = np.zeros(markers.shape, dtype=np.uint8)

    visualization[markers > 1] = 255
    visualization[markers == -1] = 127

    return visualization


def apply_grabcut(image, rect, iterations=5):

    if image is None:
        raise ValueError("Input image cannot be None")

    mask = np.zeros(image.shape[:2], np.uint8)

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image, mask, rect, background_model, foreground_model, iterations, cv2.GC_INIT_WITH_RECT
    )

    mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    result = cv2.bitwise_and(image, image, mask=mask)

    return result, mask
