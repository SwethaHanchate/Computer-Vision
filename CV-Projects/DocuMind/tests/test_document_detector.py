import cv2
import numpy as np
from src.computer_vision.document_detector import find_document_contours, find_document_boundary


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
    boundary = find_document_boundary([contour])
    assert boundary is not None
    assert len(boundary) == 4


def test_no_contours():
    boundary = find_document_boundary([])
    assert boundary is None
