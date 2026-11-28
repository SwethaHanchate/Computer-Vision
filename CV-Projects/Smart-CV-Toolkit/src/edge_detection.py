import cv2
import numpy as np

# --------------------------------------------------
# 1. Image Validation
# --------------------------------------------------


def validate_image(image):
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Invalid image.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 data type.")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color.")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Image must have 3 or 4 channels.")


# --------------------------------------------------
# 2. Convert Image to Grayscale
# --------------------------------------------------


def convert_to_grayscale(image):
    validate_image(image)

    if image.ndim == 2:
        return image.copy()

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------
# 3. Kernel Size Validation
# --------------------------------------------------


def validate_kernel_size(kernel_size):
    if not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError("Kernel size must be a positive integer.")

    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd.")

    if kernel_size not in (1, 3, 5, 7):
        raise ValueError("Kernel size must be 1, 3, 5, or 7.")


# --------------------------------------------------
# 4. Sobel Edge Detection
# --------------------------------------------------


def apply_sobel(image, direction="combined", kernel_size=3):
    gray = convert_to_grayscale(image)
    validate_kernel_size(kernel_size)

    if direction not in ("x", "y", "combined"):
        raise ValueError("Direction must be x, y, or combined.")

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)

    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)

    if direction == "x":
        result = np.abs(grad_x)
    elif direction == "y":
        result = np.abs(grad_y)
    else:
        result = cv2.magnitude(grad_x, grad_y)

    return cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------
# 5. Prewitt Edge Detection
# --------------------------------------------------


def apply_prewitt(image, direction="combined"):
    gray = convert_to_grayscale(image)

    if direction not in ("x", "y", "combined"):
        raise ValueError("Direction must be x, y, or combined.")

    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)

    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

    grad_x = cv2.filter2D(gray, cv2.CV_32F, kernel_x)
    grad_y = cv2.filter2D(gray, cv2.CV_32F, kernel_y)

    if direction == "x":
        result = np.abs(grad_x)
    elif direction == "y":
        result = np.abs(grad_y)
    else:
        result = cv2.magnitude(grad_x, grad_y)

    return cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------
# 6. Scharr Edge Detection
# --------------------------------------------------


def apply_scharr(image, direction="combined"):
    gray = convert_to_grayscale(image)

    if direction not in ("x", "y", "combined"):
        raise ValueError("Direction must be x, y, or combined.")

    grad_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)

    if direction == "x":
        result = np.abs(grad_x)
    elif direction == "y":
        result = np.abs(grad_y)
    else:
        result = cv2.magnitude(grad_x, grad_y)

    return cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------
# 7. Laplacian Edge Detection
# --------------------------------------------------


def apply_laplacian(image, kernel_size=3):
    gray = convert_to_grayscale(image)
    validate_kernel_size(kernel_size)

    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=kernel_size)

    return cv2.convertScaleAbs(laplacian)


# --------------------------------------------------
# 8. Canny Edge Detection
# --------------------------------------------------


def apply_canny(image, threshold1=50, threshold2=150, aperture_size=3, use_l2_gradient=False):
    gray = convert_to_grayscale(image)

    if threshold1 < 0 or threshold2 < 0:
        raise ValueError("Thresholds must be non-negative.")

    if threshold1 >= threshold2:
        raise ValueError("Minimum threshold must be smaller than maximum threshold.")

    if aperture_size not in (3, 5, 7):
        raise ValueError("Aperture size must be 3, 5, or 7.")

    return cv2.Canny(
        gray, threshold1, threshold2, apertureSize=aperture_size, L2gradient=use_l2_gradient
    )


# --------------------------------------------------
# 9. Gradient Magnitude
# --------------------------------------------------


def calculate_gradient_magnitude(image, kernel_size=3):
    gray = convert_to_grayscale(image)
    validate_kernel_size(kernel_size)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)

    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)

    magnitude = cv2.magnitude(grad_x, grad_y)

    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------
# 10. Gradient Direction
# --------------------------------------------------


def calculate_gradient_direction(image, kernel_size=3):
    gray = convert_to_grayscale(image)
    validate_kernel_size(kernel_size)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)

    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)

    return cv2.phase(grad_x, grad_y, angleInDegrees=True)


# --------------------------------------------------
# 11. Non-Maximum Suppression
# --------------------------------------------------


def apply_non_maximum_suppression(image, kernel_size=3):
    gray = convert_to_grayscale(image)
    validate_kernel_size(kernel_size)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)

    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)

    magnitude = cv2.magnitude(grad_x, grad_y)

    angle = np.rad2deg(np.arctan2(grad_y, grad_x)) % 180

    height, width = magnitude.shape
    suppressed = np.zeros_like(magnitude)

    # Ignore the outermost border pixels
    for y in range(1, height - 1):
        for x in range(1, width - 1):

            direction = angle[y, x]
            current = magnitude[y, x]

            if direction < 22.5 or direction >= 157.5:
                neighbor1 = magnitude[y, x - 1]
                neighbor2 = magnitude[y, x + 1]

            elif direction < 67.5:
                neighbor1 = magnitude[y - 1, x + 1]
                neighbor2 = magnitude[y + 1, x - 1]

            elif direction < 112.5:
                neighbor1 = magnitude[y - 1, x]
                neighbor2 = magnitude[y + 1, x]

            else:
                neighbor1 = magnitude[y - 1, x - 1]
                neighbor2 = magnitude[y + 1, x + 1]

            if current >= neighbor1 and current >= neighbor2:
                suppressed[y, x] = current

    return cv2.normalize(suppressed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------
# 12. Edge Thresholding
# --------------------------------------------------


def apply_edge_thresholding(edge_image, threshold=50):
    validate_image(edge_image)

    if edge_image.ndim != 2:
        raise ValueError("Edge thresholding requires a grayscale image.")

    if not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be numeric.")

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    _, result = cv2.threshold(edge_image, threshold, 255, cv2.THRESH_BINARY)

    return result


# --------------------------------------------------
# 13. Edge Overlay
# --------------------------------------------------


def create_edge_overlay(image, edge_image, color=(0, 0, 255)):
    validate_image(image)
    validate_image(edge_image)

    if edge_image.ndim != 2:
        raise ValueError("Edge image must be grayscale.")

    if image.shape[:2] != edge_image.shape[:2]:
        raise ValueError("Original image and edge image dimensions must match.")

    if not isinstance(color, tuple) or len(color) != 3:
        raise ValueError("Color must be a BGR tuple.")

    if any(not isinstance(v, int) or not 0 <= v <= 255 for v in color):
        raise ValueError("Color values must be integers from 0 to 255.")

    if image.ndim == 2:
        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        result = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        result = image.copy()

    edge_mask = edge_image > 0
    result[edge_mask] = color

    return result
