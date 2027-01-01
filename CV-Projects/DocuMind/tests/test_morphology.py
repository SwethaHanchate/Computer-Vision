import cv2
import numpy as np
import pytest

from src.computer_vision.morphology import (
    erosion,
    dilation,
    morphological_opening,
    morphological_closing,
    morphological_gradient,
    morphological_black_hat,
    morphological_top_hat,
)


def test_erosion():

    image = np.zeros((100, 100), dtype=np.uint8)
    image[30:70, 30:70] = 255

    result = erosion(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) < np.count_nonzero(image)


def test_erosion_color_image():

    image = np.full((100, 100, 3), 255, dtype=np.uint8)

    result = erosion(image)

    assert result.ndim == 2
    assert result.shape == (100, 100)


def test_erosion_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        erosion(image, kernel_size=(0, 3))


def test_erosion_invalid_iterations():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        erosion(image, iterations=0)


def test_erosion_invalid_image():

    with pytest.raises(ValueError):
        erosion(None)


def test_dilation():

    image = np.zeros((100, 100), dtype=np.uint8)
    image[30:70, 30:70] = 255

    result = dilation(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) > np.count_nonzero(image)


def test_dilation_color_image():

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = dilation(image)

    assert result.ndim == 2


def test_dilation_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        dilation(image, kernel_size=(0, 3))


def test_dilation_invalid_iterations():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        dilation(image, iterations=0)


def test_dilation_invalid_image():

    with pytest.raises(ValueError):
        dilation(None)


def test_morphological_opening():

    image = np.zeros((100, 100), dtype=np.uint8)

    # Main foreground object
    image[30:70, 30:70] = 255

    # Small isolated noise
    image[10, 10] = 255

    result = morphological_opening(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result[10, 10] == 0
    assert np.count_nonzero(result) <= np.count_nonzero(image)


def test_opening_invalid_image():

    with pytest.raises(ValueError):
        morphological_opening(None)


def test_opening_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_opening(image, kernel_size=(0, 3))


def test_opening_invalid_iterations():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_opening(image, iterations=0)


def test_morphological_closing():

    image = np.zeros((100, 100), dtype=np.uint8)

    # Foreground object with a small gap
    image[30:70, 30:48] = 255
    image[30:70, 50:70] = 255

    result = morphological_closing(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result[50, 48] == 255
    assert np.count_nonzero(result) >= np.count_nonzero(image)


def test_closing_invalid_image():

    with pytest.raises(ValueError):
        morphological_closing(None)


def test_closing_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_closing(image, kernel_size=(0, 3))


def test_closing_invalid_iterations():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_closing(image, iterations=0)


def test_morphological_gradient():

    image = np.zeros((100, 100), dtype=np.uint8)
    image[30:70, 30:70] = 255

    result = morphological_gradient(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) > 0


def test_gradient_color_image():

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = morphological_gradient(image)

    assert result.ndim == 2


def test_gradient_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_gradient(image, kernel_size=(0, 3))


def test_gradient_invalid_image():

    with pytest.raises(ValueError):
        morphological_gradient(None)


def test_morphological_top_hat():

    image = np.zeros((100, 100), dtype=np.uint8)
    image[45:55, 45:55] = 255

    result = morphological_top_hat(image, kernel_size=(21, 21))

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) > 0


def test_morphological_black_hat():

    image = np.full((100, 100), 255, dtype=np.uint8)
    image[45:55, 45:55] = 0

    result = morphological_black_hat(image, kernel_size=(21, 21))

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) > 0


def test_top_hat_invalid_image():

    with pytest.raises(ValueError):
        morphological_top_hat(None)


def test_black_hat_invalid_image():

    with pytest.raises(ValueError):
        morphological_black_hat(None)


def test_top_hat_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_top_hat(image, kernel_size=(0, 9))


def test_black_hat_invalid_kernel():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        morphological_black_hat(image, kernel_size=(0, 9))
