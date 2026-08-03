import streamlit as st

st.title("File Uploader")

file_uploader = st.file_uploader(
    label="Please upload your file",
    type=["txt"],
    accept_multiple_files=False,
)

if file_uploader is not None:
    file_name = file_uploader.name
    file_type = file_uploader.type
    file_size = file_uploader.size/1024

    st.subheader(f"File Name: {file_name}")
    st.write(f"File Type: {file_type}, File Size: {file_size:.2f} KB")

    text = file_uploader.getvalue().decode("utf-8")
    st.write(text)