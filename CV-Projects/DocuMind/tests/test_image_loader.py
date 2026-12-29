import cv2
import numpy as np
import pytest

from unittest.mock import Mock
from src.ingestion.image_loader import load_image


def create_mock_image():
    # Create a sample image
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    # Encode image into JPEG bytes
    success, encoded_image = cv2.imencode(".jpg", image)
    assert success

    # Create mock upload file
    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = encoded_image.tobytes()
    return uploaded_file


def test_valid_image():
    uploaded_file = create_mock_image()
    image = load_image(uploaded_file)
    assert isinstance(image, np.ndarray)
    assert image.shape == (100, 100, 3)


def test_no_image():
    with pytest.raises(ValueError):
        load_image(None)


def test_empty_image():
    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = b""
    with pytest.raises(ValueError):
        load_image(uploaded_file)


def test_corrupted_image():
    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = b"invalid image data"
    with pytest.raises(ValueError):
        load_image(uploaded_file)
