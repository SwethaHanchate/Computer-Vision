import cv2
import numpy as np
from src.preprocessing.image_preprocessor import validate_image


def contrast_stretch(image):
    validate_image(image)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    min_val = np.min(gray)
    max_val = np.max(gray)

    if max_val == min_val:
        return gray
    stretched = ((gray.astype(np.float32) - min_val) / (max_val - min_val)) * 255
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization(image):
    validate_image(image)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    equalized = cv2.equalizeHist(gray)
    return equalized


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    validate_image(image)
    if clip_limit <= 0:
        raise ValueError("Clip limit must be positive.")
    if len(tile_grid_size) != 2 or any(not isinstance(x, int) or x <= 0 for x in tile_grid_size):
        raise ValueError("Tile grid dimensions must be positive integers.")

    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

        enhanced_l = clahe.apply(l_channel)

        enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))

        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Grayscale image
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    return clahe.apply(image)
