import pymupdf as fitz
import numpy as np
import pytest

from unittest.mock import Mock
from src.ingestion.pdf_loader import load_pdf


def create_mock_pdf():

    pdf = fitz.open()

    pdf.new_page(width=595, height=842)
    pdf.new_page(width=595, height=842)

    pdf_bytes = pdf.tobytes()
    pdf.close()

    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = pdf_bytes

    return uploaded_file


def test_valid_pdf():

    uploaded_file = create_mock_pdf()

    pages = load_pdf(uploaded_file)

    assert len(pages) == 2
    assert isinstance(pages[0], np.ndarray)
    assert pages[0].shape[2] == 3


def test_no_pdf():

    with pytest.raises(ValueError):
        load_pdf(None)


def test_empty_pdf():

    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = b""

    with pytest.raises(ValueError):
        load_pdf(uploaded_file)


def test_corrupted_pdf():

    uploaded_file = Mock()
    uploaded_file.getvalue.return_value = b"invalid pdf data"

    with pytest.raises(ValueError):
        load_pdf(uploaded_file)
