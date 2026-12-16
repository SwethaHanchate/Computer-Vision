import cv2


def apply_threshold(image, threshold_value=127, max_value=255, threshold_type=cv2.THRESH_BINARY):
    image = validate_grayscale_image(image)
    _, thresholded_image = cv2.threshold(image, threshold_value, max_value, threshold_type)
    return thresholded_image


def apply_otsu_threshold(image):
    image = validate_grayscale_image(image)
    _, thresholded_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresholded_image


def apply_adaptive_threshold(
    image, max_value=255, method=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, block_size=11, C=2
):
    image = validate_grayscale_image(image)
    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd number greater than 1.")
    thresholded_image = cv2.adaptiveThreshold(
        image, max_value, method, cv2.THRESH_BINARY, block_size, C
    )
    return thresholded_image


def validate_grayscale_image(image):
    if image is None:
        raise ValueError("Input image cannot be None.")
    if len(image.shape) != 2:
        raise ValueError("Input image mus be grayscale.")
    return image
