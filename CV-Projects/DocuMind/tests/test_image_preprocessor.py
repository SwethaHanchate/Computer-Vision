import numpy as np
import pytest
from src.preprocessing.image_preprocessor import (
    validate_image,
    resize_image,
    convert_color_space,
    apply_guassian_blur,
    apply_median_blur,
    apply_bilateral_filter,
    normalize_image,
)

""" 
IMAGE VALIDATION
"""


def test_valid_color_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert validate_image(image) is True


def test_valid_grayscale_image():
    image = np.zeros((100, 100), dtype=np.uint8)
    assert validate_image(image) is True


def test_none_image():
    with pytest.raises(ValueError):
        validate_image(None)


def test_invalid_type():
    with pytest.raises(TypeError):
        validate_image("Not an image.")


def test_empty_image():
    image = np.array([])
    with pytest.raises(ValueError):
        validate_image(image)


def test_invalid_dimensions():
    image = np.zeros((10, 10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        validate_image(image)


def test_unsupported_channels():
    image = np.zeros((100, 100, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        validate_image(image)


"""
IMAGE RESIZING
"""


def test_resize_large_image():
    image = np.zeros((2000, 1600, 3), dtype=np.uint8)
    resized = resize_image(image)
    assert resized.shape[:2] == (1500, 1200)


def test_resize_preserves_aspect_ratio():
    image = np.zeros((2000, 1000, 3), dtype=np.uint8)
    resized = resize_image(image)
    assert resized.shape[:2] == (1600, 800)


def test_small_image_not_enlarged():
    image = np.zeros((500, 400, 3), dtype=np.uint8)
    resized = resize_image(image)
    assert resized.shape == image.shape


"""
COLOR CONVERSION
"""


def test_bgr_to_grayscale():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    converted = convert_color_space(image, "GRAY")

    assert converted.shape == (100, 100)


def test_bgr_to_rgb():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    converted = convert_color_space(image, "RGB")

    assert converted.shape == (100, 100, 3)


def test_bgr_to_hsv():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    converted = convert_color_space(image, "HSV")

    assert converted.shape == (100, 100, 3)


def test_unsupported_color_conversion():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        convert_color_space(image, "LAB")


def test_grayscale_input_rejected():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        convert_color_space(image, "GRAY")


"""
Noise Reduction
"""


### Gaussian Blur
def test_gaussian_blur_output_shape():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = apply_guassian_blur(image)
    assert result.shape == image.shape


def test_gaussian_blur_output_dtype():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = apply_guassian_blur(image)
    assert result.dtype == np.uint8


def test_gaussian_blur_invalid_kernel():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply_guassian_blur(image, kernel_size=(4, 4))


def test_gaussian_blur_grayscale():
    image = np.zeros((100, 100), dtype=np.uint8)
    result = apply_guassian_blur(image)
    assert result.shape == image.shape


### Median Blur
def test_median_blur_output_shape():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = apply_median_blur(image)
    assert result.shape == image.shape


def test_median_blur_output_dtype():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = apply_median_blur(image)
    assert result.dtype == np.uint8


def test_median_blur_invalid_kernel():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply_median_blur(image, kernel_size=4)


def test_median_blur_grayscale():
    image = np.zeros((100, 100), dtype=np.uint8)
    result = apply_median_blur(image)
    assert result.shape == image.shape


### Bilateral Filter
def test_bilateral_filter_output_shape():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = apply_bilateral_filter(image)

    assert result.shape == image.shape


def test_bilateral_filter_output_dtype():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = apply_bilateral_filter(image)

    assert result.dtype == np.uint8


def test_bilateral_filter_invalid_diameter():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_bilateral_filter(image, diameter=0)


def test_bilateral_filter_grayscale():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_bilateral_filter(image)


"""
PIXEL NORMALIZATION
"""


def test_normalization_output_range():
    image = np.array([[[0, 128, 255]]], dtype=np.uint8)

    result = normalize_image(image)

    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_normalization_output_dtype():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = normalize_image(image)

    assert result.dtype == np.float32


def test_normalization_preserves_shape():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = normalize_image(image)

    assert result.shape == image.shape


def test_normalization_grayscale():
    image = np.zeros((100, 100), dtype=np.uint8)

    result = normalize_image(image)

    assert result.shape == image.shape
    assert result.dtype == np.float32
