import numpy as np
import pytest
from src.computer_vision.image_enhancement import (
    contrast_stretch,
    histogram_equalization,
    apply_clahe,
)


def test_contrast_stretch():
    image = np.array([[50, 100], [150, 200]], dtype=np.uint8)
    result = contrast_stretch(image)
    assert result.min() == 0
    assert result.max() == 255
    assert result.dtype == np.uint8


def test_contrast_stretch_constant_image():

    image = np.full((100, 100), 120, dtype=np.uint8)

    result = contrast_stretch(image)

    assert np.array_equal(result, image)


def test_contrast_stretch_color_image():

    image = np.full((100, 100, 3), 100, dtype=np.uint8)

    result = contrast_stretch(image)

    assert result.ndim == 2
    assert result.shape == (100, 100)


def test_contrast_stretch_invalid_image():

    with pytest.raises(ValueError):
        contrast_stretch(None)


def test_histogram_equalization():

    image = np.random.randint(50, 150, (100, 100), dtype=np.uint8)

    result = histogram_equalization(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_histogram_equalization_color_image():

    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = histogram_equalization(image)

    assert result.ndim == 2
    assert result.shape == (100, 100)


def test_histogram_equalization_constant_image():

    image = np.full((100, 100), 120, dtype=np.uint8)

    result = histogram_equalization(image)

    assert np.array_equal(result, image)


def test_histogram_equalization_invalid_image():

    with pytest.raises(ValueError):
        histogram_equalization(None)


def test_clahe_grayscale():

    image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)

    result = apply_clahe(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_clahe_color():

    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    result = apply_clahe(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_clahe_invalid_clip_limit():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_clahe(image, clip_limit=0)


def test_clahe_invalid_tile_size():

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_clahe(image, tile_grid_size=(0, 8))


def test_clahe_invalid_image():

    with pytest.raises(ValueError):
        apply_clahe(None)
