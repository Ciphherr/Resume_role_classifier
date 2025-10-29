# src/data_utils.py
from pdfminer.high_level import extract_text as extract_text_from_pdf
import docx
import os

def extract_text_from_docx(path):
    """Extracts text from a .docx file using python-docx."""
    try:
        doc = docx.Document(path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        return "\n".join(full_text)
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""

def extract_resume_text(path):
    """
    Extracts text from a given file path based on its extension (.pdf, .docx, .txt).
    """
    ext = os.path.splitext(path)[1].lower()
    
    if ext == '.pdf':
        try:
            return extract_text_from_pdf(path)
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
            
    elif ext in ['.docx', '.doc']:
        return extract_text_from_docx(path)
        
    elif ext in ['.txt']:
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading TXT: {e}")
            return ""
            
    else:
        print(f"Unsupported file type: {ext}")
        return ""