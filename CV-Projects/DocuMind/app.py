import streamlit as st
from config import APP_NAME, APP_DESCRIPTION, APP_VERSION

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
