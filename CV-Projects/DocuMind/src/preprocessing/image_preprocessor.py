import cv2
import numpy as np

"""Image validation"""


def validate_image(image):
    """
    Validate an image before preprocessing.
    Parameters:
        image: Input image as a Numpy array.
    Returns:
        bool: True if image is valid.
    """
    if image is None:
        raise ValueError("Image cannot be None")
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a Numpy array.")
    if image.size == 0:
        raise ValueError("Image is empty.")
    if len(image.shape) not in (2, 3):
        raise ValueError("Invalid image dimensions.")
    if len(image.shape) == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("Unsupported number of channels.")
    return True


"""Image resizing"""


def resize_image(image, max_width=1200, max_height=1600):
    """
    Resize an image while preserving its aspect ratio.
    Parameters:
        image: Input image as a Numpy array.
        max_width: Maximum allowed width.
        max_height: Maximum allowed height.
    Returns:
        np.ndarray: Resized image.
    """
    validate_image(image)
    height, width = image.shape[:2]

    if width <= max_width and height <= max_height:
        return image

    # Calculate scaling factor
    scale = min(max_width / width, max_height / height)
    new_width = int(width * scale)
    new_height = int(height * scale)

    # Resize image
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    return resized_image


"""Color Space Conversion"""


def convert_color_space(image, conversion):
    """
    Convert an image from BGR to another color space.
    Parameters:
        image: Input BGR image.
        conversion: Target color space.
    Returns:
        np.ndarray: Converted image.
    """
    validate_image(image)
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Input must be a 3-channel BGR image.")
    conversions = {"GRAY": cv2.COLOR_BGR2GRAY, "RGB": cv2.COLOR_BGR2RGB, "HSV": cv2.COLOR_BGR2HSV}
    if conversion not in conversions:
        raise ValueError("Unsupported color conversion.")
    converted_image = cv2.cvtColor(image, conversions[conversion])
    return converted_image


"""Noise Reduction"""


def apply_guassian_blur(image, kernel_size=(5, 5)):
    """
    Reduce image noise using Gaussian blur.
    """
    validate_image(image)
    if kernel_size[0] % 2 == 0 or kernel_size[1] % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")
    return cv2.GaussianBlur(image, kernel_size, sigmaX=0)


def apply_median_blur(image, kernel_size=5):
    """
    Reduce salt-and-pepper noise using median filtering.
    """
    validate_image(image)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be an off number greater than or equal to 3.")
    return cv2.medianBlur(image, kernel_size)


def apply_bilateral_filter(image, diameter=9, sigma_color=75, sigma_space=75):
    """
    Reduce noise while preserving image edges.
    """
    validate_image(image)
    if diameter <= 0:
        raise ValueError("Diameter must be positive.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Sigma values must be positive.")
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Bilateral filtering requires a 3-channel image.")
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


"""Pixel Normalization"""


def normalize_image(image):
    """
    Normalize image pixel values to the range 0-1.
    """
    validate_image(image)
    normalized_image = image.astype(np.float32) / 255.0
    return normalized_image
