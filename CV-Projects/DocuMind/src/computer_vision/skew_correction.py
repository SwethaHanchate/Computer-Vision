import cv2
import numpy as np

from src.preprocessing.image_preprocessor import validate_image


def detect_skew_angle_hough(image, min_line_length=50, max_line_gap=10, angle_threshold=45):
    validate_image(image)

    if min_line_length <= 0:
        raise ValueError("min_line_length must be positive.")

    if max_line_gap < 0:
        raise ValueError("max_line_gap cannot be negative.")

    if not 0 < angle_threshold <= 90:
        raise ValueError("angle_threshold must be between 0 and 90.")

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Detect edges
    edges = cv2.Canny(gray, 50, 150)

    # Detect line segments
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if lines is None:
        return 0.0

    angles = []
    weights = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)

        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

        # Keep only nearly horizontal lines
        if abs(angle) <= angle_threshold:
            length = np.hypot(x2 - x1, y2 - y1)

            angles.append(angle)
            weights.append(length)

    if not angles:
        return 0.0

    # Weighted average gives longer lines more influence
    skew_angle = np.average(angles, weights=weights)

    return float(skew_angle)


def correct_skew(image, angle):
    validate_image(image)

    if not isinstance(angle, (int, float)):
        raise ValueError("Angle must be numeric.")

    height, width = image.shape[:2]
    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    corrected = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    return corrected


def detect_skew_angle_projection(image, angle_range=10, angle_step=0.5):
    validate_image(image)

    if angle_range <= 0 or angle_range > 45:
        raise ValueError("angle_range must be between 0 and 45.")

    if angle_step <= 0 or angle_step > angle_range:
        raise ValueError("angle_step must be positive and <= angle_range.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Convert dark text to white foreground
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    height, width = binary.shape
    center = (width // 2, height // 2)

    best_angle = 0.0
    best_score = -1.0

    angles = np.arange(-angle_range, angle_range + angle_step / 2, angle_step)

    for angle in angles:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated = cv2.warpAffine(
            binary, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0
        )

        # Sum foreground pixels along each row
        projection = np.sum(rotated, axis=1, dtype=np.float64)

        # Strong horizontal alignment produces higher variance
        score = np.var(projection)

        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle
