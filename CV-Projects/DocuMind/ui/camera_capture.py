import streamlit as st
from src.ingestion.image_loader import load_image


def render_camera_capture():
    st.subheader("Capture Document")
    captured_file = st.camera_input("Take a picture of your document")
    if captured_file is None:
        return None
    image = load_image(captured_file)
    st.image(image, channels="BGR", caption="Captured Document", use_container_width=True)
    return image
