import streamlit as st
from config import APP_NAME, APP_DESCRIPTION, APP_VERSION
from src.ingestion.file_upload import validate_file
from src.ingestion.image_loader import load_image
from src.ingestion.pdf_loader import load_pdf
from ui.camera_capture import render_camera_capture

# Page Configuration

st.set_page_config(
    page_title=APP_NAME, page_icon="📄", layout="wide", initial_sidebar_state="expanded"
)


# Application Header

st.title("📄 DocuMind")
st.subheader(APP_DESCRIPTION)
st.caption(f"Version: {APP_VERSION}")
st.divider()


# Sidebar Navigation

st.sidebar.title("DocuMind")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Document Upload",
        "Vision Studio",
        "OCR & Extraction",
        "Classification",
        "Analytics",
        "History",
    ],
)


# Main Content

if page == "Dashboard":
    st.header("Welcome to DocuMind")
    st.write("An intelligent platform for processing, " "analysing and understanding documents.")
    st.info("Your document processing workspace " "will appear here.")

elif page == "Document Upload":
    st.header("Document Ingestion")
    st.write("Upload or capture a document for processing.")

    upload_tab, camera_tab = st.tabs(["Upload Document", "Capture Document"])

    # Upload Document
    with upload_tab:

        uploaded_file = st.file_uploader(
            "Choose an image or PDF", type=["jpg", "jpeg", "png", "pdf"]
        )

        if uploaded_file is not None:

            is_valid, message = validate_file(uploaded_file)

            if is_valid:

                st.success(message)

                file_extension = uploaded_file.name.split(".")[-1].lower()

                if file_extension == "pdf":

                    pages = load_pdf(uploaded_file)

                    st.success(f"Successfully loaded {len(pages)} PDF pages.")

                    for index, page_image in enumerate(pages):

                        st.image(
                            page_image,
                            channels="BGR",
                            caption=f"PDF Page {index + 1}",
                            use_container_width=True,
                        )

                else:

                    image = load_image(uploaded_file)

                    st.image(
                        image, channels="BGR", caption="Uploaded Document", use_container_width=True
                    )

            else:
                st.error(message)

    # Camera Capture
    with camera_tab:

        captured_image = render_camera_capture()
