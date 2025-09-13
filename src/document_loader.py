import os
import tempfile
from PyPDF2 import PdfReader
import docx

def load_document(uploaded_file):
    # Dosya uzantısını kontrol et
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()

    # Geçici dosya oluştur
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_file_path = tmp_file.name

    text = ""
    if file_extension == ".pdf":
        text = load_pdf(temp_file_path)
    elif file_extension == ".docx":
        text = load_docx(temp_file_path)
    elif file_extension == ".txt":
        text = load_txt(temp_file_path)
    else:
        raise ValueError("Desteklenmeyen dosya formatı!")

    return text

def load_pdf(file_path):
    text = ""
    reader = PdfReader(file_path)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def load_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()
    
