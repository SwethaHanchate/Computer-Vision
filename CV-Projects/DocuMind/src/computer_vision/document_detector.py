import cv2
import numpy as np
from src.preprocessing.image_preprocessor import validate_image


def normalize_illumination(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Improve local contrast under uneven lighting using CLAHE.
    """
    validate_image(image)

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    return clahe.apply(gray)


def preprocess_for_detection(image):
    """
    Prepare a document image for robust boundary detection.
    """
    validate_image(image)

    # 1. Improve local contrast
    normalized = normalize_illumination(image)

    # 2. Reduce noise while preserving edges
    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)

    # 3. Detect edges
    edges = cv2.Canny(blurred, 50, 150)

    # 4. Connect small gaps in document boundaries
    kernel = np.ones((5, 5), dtype=np.uint8)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return closed_edges


def find_document_contours(edges):
    """
    Find contours from the detected edge image.
    """
    if edges is None:
        raise ValueError("Edge image cannot be None.")
    if len(edges.shape) != 2:
        raise ValueError("Input must be a grayscale edge image.")

    contours, hierarchy = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # Sort contours by area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    return contours, hierarchy


def find_document_boundary(contours, image_shape, min_area_ratio=0.10):
    """
    Identify the largest four-sided document boundary.
    """
    if not contours:
        return None

    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width

    # Examine larger contour
    for contour in contours:
        contour_area = cv2.contourArea(contour)

        # Ignore contours that are too small
        if contour_area < image_area * min_area_ratio:
            continue

        # Calculate perimeter
        perimeter = cv2.arcLength(contour, True)
        # Approximate contour into a polygon
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        # Document boundary should have 4 contours
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx

    return None


def detect_and_correct_document(image):
    """
    Detect document boundaries and correct perspective.
    """

    validate_image(image)

    # 1. Generate Canny edges
    edges = preprocess_for_detection(image)

    # 2. Generate adaptive threshold mask
    adaptive_mask = detect_adaptive_edges(image)

    # 3. Generate contours from both methods
    contours = find_document_contours(edges, adaptive_mask)

    # 4. Select the highest-scoring document candidate
    boundary = select_best_document_candidate(contours, image.shape)

    if boundary is None:
        raise ValueError("Document boundary not detected.")

    # 5. Order the four corners
    from src.computer_vision.perspective_correction import order_points, correct_perspective

    ordered_points = order_points(boundary.reshape(4, 2))

    # 6. Correct perspective
    corrected_image = correct_perspective(image, ordered_points)

    return corrected_image


def create_document_mask(image):
    """
    Separate the bright document region from its background.
    """
    validate_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def detect_adaptive_edges(image):
    """
    Generate a document boundary mask using adaptive thresholding.
    """
    validate_image(image)

    normalized = normalize_illumination(image)

    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)

    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )

    # Connect small gaps in document boundaries
    kernel = np.ones((5, 5), dtype=np.uint8)

    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return cleaned


def find_document_contours(*images):
    """
    Generate contour candidates from multiple detection methods.
    """
    if not images:
        raise ValueError("At least one image is required.")

    all_contours = []

    for image in images:
        if image is None:
            raise ValueError("Input image cannot be None.")

        if len(image.shape) != 2:
            raise ValueError("Input must be a grayscale image.")

        contours, _ = cv2.findContours(image.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        all_contours.extend(contours)

    # Sort all candidates by area
    all_contours.sort(key=cv2.contourArea, reverse=True)

    return all_contours


def score_document_candidate(contour, image_shape):
    """
    Score a contour based on document-like geometric properties.

    Returns:
        float: Candidate score between 0.0 and 1.0.
    """

    # 1. Calculate image dimensions
    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width

    # 2. Calculate contour area
    contour_area = cv2.contourArea(contour)

    if contour_area <= 0:
        return 0.0

    # 3. Calculate area ratio
    area_ratio = contour_area / image_area

    # Reject candidates smaller than 5% of image area
    if area_ratio < 0.05:
        return 0.0

    # 4. Calculate perimeter
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return 0.0

    # 5. Approximate contour into a polygon
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

    # Document candidate must have four corners
    if len(approx) != 4:
        return 0.0

    # 6. Check convexity
    if not cv2.isContourConvex(approx):
        return 0.0

    # 7. Calculate rectangularity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area <= 0:
        return 0.0

    rectangularity = contour_area / hull_area

    # 8. Calculate aspect ratio
    x, y, width, height = cv2.boundingRect(approx)

    if width <= 0 or height <= 0:
        return 0.0

    aspect_ratio = max(width, height) / min(width, height)

    # Reject extremely elongated candidates
    if aspect_ratio > 2.0:
        return 0.0

    # 9. Calculate aspect ratio similarity
    expected_ratio = 1.414

    aspect_score = max(0.0, 1.0 - abs(aspect_ratio - expected_ratio) / expected_ratio)

    # 10. Calculate final weighted score
    area_score = min(area_ratio / 0.5, 1.0)

    score = 0.40 * area_score + 0.35 * rectangularity + 0.25 * aspect_score

    return max(0.0, min(score, 1.0))


def select_best_document_candidate(contours, image_shape):
    """
    Select the highest-scoring document boundary.
    """

    best_candidate = None
    best_score = 0.0

    for contour in contours:

        score = score_document_candidate(contour, image_shape)

        if score > best_score:
            perimeter = cv2.arcLength(contour, True)

            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

            best_candidate = approx
            best_score = score

    return best_candidate
