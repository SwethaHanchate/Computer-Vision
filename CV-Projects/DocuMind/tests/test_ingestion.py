from unittest.mock import Mock
from src.ingestion.file_upload import validate_file


def test_valid_pdf():
    file = Mock()
    file.name = "invoice.pdf"
    file.size = 1024 * 1024
    result, message = validate_file(file)
    assert result is True


def test_unsupported_format():
    file = Mock()
    file.name = "document.exe"
    file.size = 1024
    result, message = validate_file(file)
    assert result is False


def test_file_too_large():
    file = Mock()
    file.name = "document.pdf"
    file.size = 25 * 1024 * 1024
    result, message = validate_file(file)
    assert result is False
