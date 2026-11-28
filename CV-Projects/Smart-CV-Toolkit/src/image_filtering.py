import cv2
import numpy as np


def validate_image(image):
    """Validate input image."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Invalid image.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type.")


def validate_kernel_size(kernel_size):
    """Ensure kernel size is a positive odd integer."""
    if not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError("Kernel size must be a positive integer.")

    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd.")


def apply_mean_filter(image, kernel_size=5):
    """Apply mean (averaging) filter to an image."""
    validate_image(image)
    validate_kernel_size(kernel_size)

    return cv2.blur(image, (kernel_size, kernel_size))


def apply_gaussian_filter(image, kernel_size=5, sigma=0):
    """Apply Gaussian smoothing to an image."""
    validate_image(image)
    validate_kernel_size(kernel_size)

    if sigma < 0:
        raise ValueError("Sigma must be zero or greater.")

    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma)


def apply_median_filter(image, kernel_size=5):
    """Apply median filtering to remove impulse noise."""
    validate_image(image)
    validate_kernel_size(kernel_size)

    return cv2.medianBlur(image, kernel_size)


def apply_bilateral_filter(image, diameter=9, sigma_color=75, sigma_space=75):
    """Apply bilateral filtering while preserving image edges."""
    validate_image(image)

    if diameter <= 0:
        raise ValueError("Diameter must be greater than zero.")

    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Sigma values must be greater than zero.")

    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


def apply_basic_sharpening(image):
    """Sharpen an image using a sharpening kernel."""
    validate_image(image)

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

    return cv2.filter2D(image, -1, kernel)


def apply_laplacian_sharpening(image):
    """Sharpen an image using the Laplacian operator."""
    validate_image(image)

    laplacian = cv2.Laplacian(image, cv2.CV_32F, ksize=3)

    sharpened = image.astype(np.float32) - laplacian

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_unsharp_masking(image, strength=1.5, sigma=1.0):
    """Sharpen an image by adding a scaled detail mask."""
    validate_image(image)

    if strength < 0:
        raise ValueError("Strength must be zero or greater.")

    if sigma <= 0:
        raise ValueError("Sigma must be greater than zero.")

    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)

    original = image.astype(np.float32)
    blurred = blurred.astype(np.float32)

    mask = original - blurred
    sharpened = original + strength * mask

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_high_boost_filtering(image, boost_factor=1.5, sigma=1.0):
    """Apply high-boost filtering using a Gaussian-blurred image."""
    validate_image(image)

    if boost_factor < 1:
        raise ValueError("Boost factor must be at least 1.")

    if sigma <= 0:
        raise ValueError("Sigma must be greater than zero.")

    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)

    original = image.astype(np.float32)
    blurred = blurred.astype(np.float32)

    mask = original - blurred

    sharpened = blurred + boost_factor * mask

    return np.clip(sharpened, 0, 255).astype(np.uint8)
