import numpy as np
import cv2


def order_points(points):
    """
    Order four points: TL, TR, BR, BL.
    """
    points = np.array(points, dtype="float32").reshape(4, 2)
    ordered = np.zeros((4, 2), dtype="float32")

    # Sum of coordinates: minimum=TL, maximum=TR
    coordinate_sum = points.sum(axis=1)
    ordered[0] = points[np.argmin(coordinate_sum)]
    ordered[2] = points[np.argmax(coordinate_sum)]

    # Difference
    coordinate_diff = np.diff(points, axis=1).flatten()
    ordered[1] = points[np.argmin(coordinate_diff)]
    ordered[3] = points[np.argmax(coordinate_diff)]

    return ordered


def calculate_document_dimensions(ordered_points):
    """
    Calculate width and height of the corrected document.
    """
    top_left, top_right, bottom_right, bottom_left = ordered_points

    # Calculate top and bottom edge lengths
    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)

    # Calculate left and right edge lengths
    height_left = np.linalg.norm(bottom_left - top_left)
    height_right = np.linalg.norm(bottom_right - bottom_left)

    # Select maximum dimensions
    width = int(max(width_top, width_bottom))
    height = int(max(height_left, height_right))

    return width, height


def correct_perspective(image, ordered_points):
    """
    Apply perspective transformation to straighten a document.
    """
    width, height = calculate_document_dimensions(ordered_points)
    if width <= 0 or height <= 0:
        raise ValueError("Invalid document dimensions.")

    # Define destination corner coordinates
    destination_points = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32"
    )

    # Calculate homography matrix
    matrix = cv2.getPerspectiveTransform(ordered_points, destination_points)

    # Apply perspective transformation
    wraped = cv2.warpPerspective(image, matrix, (width, height))

    return wraped
