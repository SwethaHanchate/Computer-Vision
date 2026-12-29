import pymupdf as fitz
import cv2
import numpy as np


def load_pdf(uploaded_file, zoom=2.0):
    """
    Load a PDF and convert every page into an OpenCV image.
    Parameters:
        uploaded_file: Streamlit UploadedFile object
        zoom: Rendering scale factor
    Returns:
        list: PDF pages as BGR NumPy arrays
    """
    if uploaded_file is None:
        raise ValueError("No PDF uploaded.")

    pdf_bytes = uploaded_file.getvalue()
    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_document:
            if pdf_document.page_count == 0:
                raise ValueError("PDF contains no pages.")
            pages = []
            for page in pdf_document:
                # Render a pdf page into a pixel image
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False
                )
                # Convert pixel data into Numpy array
                image = np.frombuffer(pixmap.samples, dtype=np.uint8)
                image = image.reshape(pixmap.height, pixmap.width, pixmap.n)
                # Convert RGB to OpenCV BGR
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                pages.append(image)
            return pages

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(f"Unable to read or render PDF: {error}") from error
