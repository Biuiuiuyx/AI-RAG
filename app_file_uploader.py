import time
import streamlit as st
from knowledge_base import KnowledgeBaseService

st.title("File Uploader")

file_uploader = st.file_uploader(
    label="Please upload your file",
    type=["txt"],
    accept_multiple_files=False,
)
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if file_uploader is not None:
    file_name = file_uploader.name
    file_type = file_uploader.type
    file_size = file_uploader.size / 1024

    st.subheader(f"File Name: {file_name}")
    st.write(f"File Type: {file_type}, File Size: {file_size:.2f} KB")

    text = file_uploader.getvalue().decode("utf-8")
    with st.spinner("Uploading..."):
        time.sleep(1)
        res = st.session_state["service"].upload_by_str(text, file_name)
        if res:
            st.write("File Uploaded Successfully")
        else:
            st.write("File Already Uploaded")