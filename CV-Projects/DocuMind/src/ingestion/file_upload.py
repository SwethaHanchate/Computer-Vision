from pathlib import Path
from config import SUPPORTED_DOCUMENT_FORMATS, SUPPORTED_IMAGE_FORMATS, MAX_UPLOAD_SIZE_MB


def validate_file(uploaded_file):
    """
    Validate uploaded document format and size.
    Parameters:
        uploaded_file: Streamlit uploaded file object.
    Returns:
        tuple: (is_valid, message)
    """
    if uploaded_file is None:
        return False, "No file uploaded."

    # Extract file extension
    file_extension = Path(uploaded_file.name).suffix.lower()

    # Validate file format
    supported_formats = SUPPORTED_IMAGE_FORMATS + SUPPORTED_DOCUMENT_FORMATS
    if file_extension not in supported_formats:
        return False, "Unsupported file format."

    # Validate file size
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_UPLOAD_SIZE_MB:
        return False, "File exceeds maximum allowed size."

    return True, "File validation successful"
