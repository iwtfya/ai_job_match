import pdfplumber
from docx import Document
import re
import os

def parse_resume(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        return parse_pdf(file_path)
    elif ext == '.docx':
        return parse_docx(file_path)
    elif ext == '.txt':
        return parse_txt(file_path)  # ⬅️ 增加这一行
    else:
        return {"status": "error", "raw_text": "", "page_count": 0, "has_table": False}

def parse_txt(file_path: str):
    """新增的 TXT 解析逻辑"""
    try:
        # 尝试用 utf-8 读取，如果失败尝试 gbk
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='gbk') as f:
                content = f.read()
        
        return {
            "status": "success",
            "raw_text": clean_text(content),
            "page_count": 1,
            "has_table": False
        }
    except Exception as e:
        return {"status": "error", "raw_text": str(e), "page_count": 0, "has_table": False}

# --- parse_pdf, parse_docx, clean_text 保持不变 ---
def parse_pdf(file_path: str):
    text_parts = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text: text_parts.append(page_text)
        return {"status": "success", "raw_text": clean_text("\n".join(text_parts)), "page_count": len(text_parts), "has_table": False}
    except:
        return {"status": "error", "raw_text": "", "page_count": 0, "has_table": False}

def parse_docx(file_path: str):
    try:
        doc = Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        return {"status": "success", "raw_text": clean_text(text), "page_count": 1, "has_table": False}
    except:
        return {"status": "error", "raw_text": "", "page_count": 0, "has_table": False}

def clean_text(raw_text: str) -> str:
    raw_text = re.sub(r"[\x00-\x1f\x7f]", "", raw_text)
    raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)
    return raw_text.strip()