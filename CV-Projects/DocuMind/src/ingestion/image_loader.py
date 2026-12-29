import cv2
import numpy as np


def load_image(uploaded_file):
    """
    Decode an uploaded image into an OpenCV image array.
    Parameters:
        uploaded_file: Streamlit UploadedFile object
    Returns:
        np.ndarray: Decoded image in BGR format
    """
    if uploaded_file is None:
        raise ValueError("No image uploaded.")

    # Read uploaded image as bytes
    image_bytes = uploaded_file.getvalue()
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    # Convert bytes into NumPy array
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    # Decode image using OpenCV
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    # Check if decoding was successful
    if image is None:
        raise ValueError("Unable to decode image.")

    return image
