import time
import io
import os
import tempfile
import streamlit as st
from knowledge_base import KnowledgeBaseService

st.title("File Uploader")

file_uploader = st.file_uploader(
    label="Please upload your file",
    type=["txt", "doc", "docx"],
    accept_multiple_files=False,
)


def extract_text(file_uploader):
    """Extract text from uploaded file, supporting txt, doc, and docx formats."""
    file_name = file_uploader.name.lower()
    file_bytes = file_uploader.getvalue()

    if file_name.endswith(".txt"):
        return file_bytes.decode("utf-8")

    elif file_name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join([p.text for p in doc.paragraphs])

    elif file_name.endswith(".doc"):
        # Try textract first
        try:
            import textract
            with tempfile.NamedTemporaryFile(delete=False, suffix='.doc') as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            text = textract.process(tmp_path).decode('utf-8')
            os.unlink(tmp_path)
            return text
        except Exception:
            pass

        # Fallback to pywin32 on Windows
        try:
            import win32com.client as win32
            with tempfile.NamedTemporaryFile(delete=False, suffix='.doc') as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            word = win32.Dispatch("Word.Application")
            word.Visible = False
            doc = word.Documents.Open(os.path.abspath(tmp_path))
            text = doc.Content.Text
            doc.Close()
            word.Quit()
            os.unlink(tmp_path)
            return text
        except Exception:
            pass

        st.error("暂不支持 .doc 格式（未安装 textract 或 pywin32），请转换为 .docx 后上传。")
        return None

    else:
        st.error(f"不支持的文件格式：{file_name}")
        return None


if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if file_uploader is not None:
    file_name = file_uploader.name
    file_type = file_uploader.type
    file_size = file_uploader.size / 1024

    st.subheader(f"File Name: {file_name}")
    st.write(f"File Type: {file_type}, File Size: {file_size:.2f} KB")

    text = extract_text(file_uploader)
    if text is not None:
        with st.spinner("Uploading..."):
            time.sleep(1)
            res = st.session_state["service"].upload_by_str(text, file_name)
            if res:
                st.write("File Uploaded Successfully")
            else:
                st.write("File Already Uploaded")