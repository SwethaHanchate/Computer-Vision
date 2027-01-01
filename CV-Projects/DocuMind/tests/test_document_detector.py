import cv2
import pytest
import numpy as np
from src.computer_vision.document_detector import (
    find_document_contours,
    find_document_boundary,
    detect_and_correct_document,
    normalize_illumination,
    detect_adaptive_edges,
    score_document_candidate,
    select_best_document_candidate,
)
from src.computer_vision.perspective_correction import (
    order_points,
    calculate_document_dimensions,
    correct_perspective,
)


def test_find_contours():
    edges = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(edges, (50, 50), (250, 250), 255, 2)
    contours, hirerchy = find_document_contours(edges)
    assert len(contours) > 0
    assert hirerchy is not None


def test_none_input():
    try:
        find_document_contours(None)
        assert False
    except ValueError:
        assert True


def test_find_four_corner_boundary():
    contour = np.array([[[50, 50]], [[250, 50]], [[250, 250]], [[50, 250]]], dtype=np.int32)
    boundary = find_document_boundary([contour], (400, 400, 3))
    assert boundary is not None
    assert len(boundary) == 4


def test_no_contours():
    boundary = find_document_boundary([], (400, 400, 3))
    assert boundary is None


def test_order_points():
    points = np.array([[300, 300], [50, 50], [300, 50], [50, 300]])
    ordered = order_points(points)
    expected = np.array([[50, 50], [300, 50], [300, 300], [50, 300]])
    assert np.allclose(ordered, expected)


def test_calculate_document_dimensions():
    points = np.array([[50, 50], [250, 50], [250, 350], [50, 350]], dtype="float32")
    width, height = calculate_document_dimensions(points)
    assert width == 200
    assert height == 300


def test_correct_perspective():
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    points = np.array([[50, 50], [250, 50], [250, 350], [50, 350]], dtype="float32")

    warped = correct_perspective(image, points)

    assert warped is not None
    assert warped.shape == (300, 200, 3)


def test_detect_and_correct_document():
    image = np.zeros((400, 400, 3), dtype=np.uint8)

    # Draw a white document rectangle
    cv2.rectangle(image, (50, 50), (350, 350), (255, 255, 255), 3)

    corrected = detect_and_correct_document(image)

    assert corrected is not None
    assert corrected.ndim == 3
    assert corrected.shape[2] == 3


def test_normalize_illumination():
    image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)

    result = normalize_illumination(image)

    assert result.shape == (300, 400)
    assert result.dtype == np.uint8


def test_normalize_illumination_grayscale():
    image = np.random.randint(0, 256, (300, 400), dtype=np.uint8)

    result = normalize_illumination(image)

    assert result.shape == (300, 400)
    assert result.dtype == np.uint8


def test_detect_adaptive_edges_color_image():
    image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)

    result = detect_adaptive_edges(image)

    assert result.shape == (300, 400)
    assert result.dtype == np.uint8


def test_detect_adaptive_edges_grayscale_image():
    image = np.random.randint(0, 256, (300, 400), dtype=np.uint8)

    result = detect_adaptive_edges(image)

    assert result.shape == (300, 400)
    assert result.dtype == np.uint8


def test_detect_adaptive_edges_none_input():
    with pytest.raises(ValueError):
        detect_adaptive_edges(None)


def test_detect_adaptive_edges_binary_output():
    image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)

    result = detect_adaptive_edges(image)

    unique_values = np.unique(result)

    assert set(unique_values).issubset({0, 255})


def test_find_contours_multiple_images():
    image1 = np.zeros((300, 400), dtype=np.uint8)
    image2 = np.zeros((300, 400), dtype=np.uint8)

    cv2.rectangle(image1, (30, 30), (200, 200), 255, 2)
    cv2.rectangle(image2, (100, 100), (350, 250), 255, 2)

    contours = find_document_contours(image1, image2)

    assert len(contours) >= 2


def test_find_contours_no_images():
    with pytest.raises(ValueError):
        find_document_contours()


def test_find_contours_invalid_image():
    with pytest.raises(ValueError):
        find_document_contours(None)


def test_find_contours_multiple_image_sorting():
    image1 = np.zeros((300, 400), dtype=np.uint8)
    image2 = np.zeros((300, 400), dtype=np.uint8)

    cv2.rectangle(image1, (20, 20), (100, 100), 255, 2)
    cv2.rectangle(image2, (50, 50), (300, 250), 255, 2)

    contours = find_document_contours(image1, image2)

    areas = [cv2.contourArea(c) for c in contours]

    assert areas == sorted(areas, reverse=True)


def test_score_valid_document_candidate():
    image_shape = (400, 400, 3)

    contour = np.array([[[50, 50]], [[350, 50]], [[350, 350]], [[50, 350]]], dtype=np.int32)

    score = score_document_candidate(contour, image_shape)

    assert 0.0 < score <= 1.0


def test_score_invalid_candidate():
    image_shape = (400, 400, 3)

    contour = np.array([[[50, 50]], [[150, 50]], [[150, 100]], [[50, 100]]], dtype=np.int32)

    score = score_document_candidate(contour, image_shape)

    assert score == 0.0


def test_select_best_document_candidate():
    image_shape = (400, 400, 3)

    small = np.array([[[20, 20]], [[100, 20]], [[100, 100]], [[20, 100]]], dtype=np.int32)

    large = np.array([[[50, 50]], [[350, 50]], [[350, 350]], [[50, 350]]], dtype=np.int32)

    result = select_best_document_candidate([small, large], image_shape)

    assert result is not None
    assert len(result) == 4


def test_select_best_document_candidate_empty():
    result = select_best_document_candidate([], (400, 400, 3))

    assert result is None
