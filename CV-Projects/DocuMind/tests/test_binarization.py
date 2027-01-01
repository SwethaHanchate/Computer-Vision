import cv2
import numpy as np
import pytest

from src.computer_vision.binarization import (
    global_thresholding,
    otsu_thresholding,
    adaptive_mean_thresholding,
    adaptive_gaussian_thresholding,
)


def test_global_thresholding():

    image = np.array([[50, 100], [150, 200]], dtype=np.uint8)

    result = global_thresholding(image, threshold=127)

    expected = np.array([[0, 0], [255, 255]], dtype=np.uint8)

    assert np.array_equal(result, expected)


def test_global_thresholding_color_image():

    image = np.full((50, 50, 3), 200, dtype=np.uint8)

    result = global_thresholding(image)

    assert result.ndim == 2
    assert result.shape == (50, 50)


def test_global_thresholding_invalid_threshold():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        global_thresholding(image, threshold=300)


def test_global_thresholding_invalid_image():

    with pytest.raises(ValueError):
        global_thresholding(None)


def test_otsu_thresholding():

    image = np.zeros((100, 100), dtype=np.uint8)
    image[:, 50:] = 200

    binary, threshold = otsu_thresholding(image)

    assert binary.shape == image.shape
    assert binary.dtype == np.uint8
    assert 0 <= threshold <= 255
    assert set(np.unique(binary)).issubset({0, 255})


def test_otsu_thresholding_color_image():

    image = np.full((100, 100, 3), 200, dtype=np.uint8)

    binary, threshold = otsu_thresholding(image)

    assert binary.ndim == 2
    assert binary.shape == (100, 100)


def test_otsu_thresholding_invalid_image():

    with pytest.raises(ValueError):
        otsu_thresholding(None)


def test_adaptive_mean_thresholding():

    image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

    result = adaptive_mean_thresholding(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_mean_color_image():

    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = adaptive_mean_thresholding(image)

    assert result.ndim == 2


def test_adaptive_mean_invalid_block_size():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        adaptive_mean_thresholding(image, block_size=10)


def test_adaptive_mean_invalid_image():

    with pytest.raises(ValueError):
        adaptive_mean_thresholding(None)


def test_adaptive_gaussian_thresholding():

    image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

    result = adaptive_gaussian_thresholding(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_gaussian_color_image():

    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = adaptive_gaussian_thresholding(image)

    assert result.ndim == 2


def test_adaptive_gaussian_invalid_block_size():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        adaptive_gaussian_thresholding(image, block_size=2)


def test_adaptive_gaussian_invalid_image():

    with pytest.raises(ValueError):
        adaptive_gaussian_thresholding(None)
