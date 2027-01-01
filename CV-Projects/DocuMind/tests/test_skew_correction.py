import cv2
import numpy as np
import pytest

from src.computer_vision.skew_correction import (
    detect_skew_angle_hough,
    correct_skew,
    detect_skew_angle_projection,
)


def create_document(angle=0):
    """Create a synthetic document with horizontal text-like lines."""
    image = np.full((600, 800), 255, dtype=np.uint8)

    for y in range(100, 500, 40):
        cv2.line(image, (100, y), (700, y), 0, 3)

    if angle != 0:
        center = (400, 300)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        image = cv2.warpAffine(image, matrix, (800, 600), borderValue=255)

    return image


# Test 1: Horizontal document
def test_horizontal_document():
    image = create_document(angle=0)

    angle = detect_skew_angle_hough(image)

    assert abs(angle) < 1.0


# Test 2: Rotated document
def test_rotated_document():
    image = create_document(angle=5)

    angle = detect_skew_angle_hough(image)

    assert abs(angle) > 2.0
    assert abs(angle) < 8.0


# Test 3: No detectable lines
def test_no_detectable_lines():
    image = np.full((300, 300), 255, dtype=np.uint8)

    angle = detect_skew_angle_hough(image)

    assert angle == 0.0


# Test 4: Invalid image
@pytest.mark.parametrize("image", [None, np.array([])])
def test_invalid_image(image):
    with pytest.raises(ValueError):
        detect_skew_angle_hough(image)


# Test 5: Invalid parameters
@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_line_length": 0},
        {"min_line_length": -10},
        {"max_line_gap": -1},
        {"angle_threshold": 0},
        {"angle_threshold": 91},
    ],
)
def test_invalid_parameters(kwargs):
    image = create_document()

    with pytest.raises(ValueError):
        detect_skew_angle_hough(image, **kwargs)


def test_correct_skew_preserves_dimensions():
    image = create_document(angle=5)

    corrected = correct_skew(image, 5)

    assert corrected.shape == image.shape


def test_correct_skew_zero_angle():
    image = create_document(angle=0)

    corrected = correct_skew(image, 0)

    assert np.array_equal(corrected, image)


def test_correct_skew_invalid_angle():
    image = create_document()

    with pytest.raises(ValueError):
        correct_skew(image, "five")


def test_projection_horizontal_document():
    image = create_document(angle=0)

    angle = detect_skew_angle_projection(image)

    assert abs(angle) <= 0.5


def test_projection_rotated_document():
    image = create_document(angle=5)

    angle = detect_skew_angle_projection(image)

    assert abs(angle) > 2.0
    assert abs(angle) < 8.0


def test_projection_blank_image():
    image = np.full((300, 300), 255, dtype=np.uint8)

    angle = detect_skew_angle_projection(image)

    assert angle == -10.0 or angle == 0.0
