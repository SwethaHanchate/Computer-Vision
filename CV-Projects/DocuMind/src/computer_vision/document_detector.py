import cv2
from src.preprocessing.image_preprocessor import validate_image


def preprocess_for_detection(image):
    """
    Prepare a document image for boundary detection.
    """
    validate_image(image)

    # Convert BGR to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Detect edges
    edges = cv2.Canny(blurred, 50, 150)

    return edges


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


def find_document_boundary(contours):
    """
    Identify the largest four-sided document boundary.
    """
    if not contours:
        return None

    # Examine larger contour
    for contour in contours:
        # Calculate perimeter
        perimeter = cv2.arcLength(contour, True)
        # Approximate contour into a polygon
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        # Document boundary should have 4 contours
        if len(approx) == 4:
            return approx

    return None
