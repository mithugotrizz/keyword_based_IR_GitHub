"""
Document text extraction module for Smart Document Search.
Supports extracting text from PDF files (.pdf) using PyMuPDF (block-based layout extraction)
and plain text files (.txt) using robust multi-encoding detection and normalization.
Does not use AI models, external APIs, or OCR.
"""

import os
import re
import unicodedata
from typing import Tuple, List, Dict, Any, Optional
import pymupdf
try:
    import charset_normalizer
except ImportError:
    charset_normalizer = None


class DocumentExtractionError(Exception):
    """Custom exception raised when document text extraction fails."""
    pass


def clean_pdf_block_text(text: str) -> str:
    """
    Clean and normalize text extracted from a PyMuPDF text block:
    1. Normalize Unicode representation (NFKC).
    2. Normalize line endings (CRLF/CR -> LF).
    3. Remove soft hyphens (\\u00ad).
    4. Rejoin words broken across line wraps by line-end hyphenation (e.g. 'schedul-\\ning' -> 'scheduling').
    5. Join soft line breaks within a paragraph with spaces, preserving paragraph breaks (\\n\\n).
    6. Normalize multiple horizontal spaces.
    """
    if not text:
        return ""

    # Normalize Unicode characters
    normalized = unicodedata.normalize('NFKC', text)

    # Standardize line breaks
    normalized = normalized.replace('\r\n', '\n').replace('\r', '\n')

    # Remove soft hyphens (U+00AD) and broken soft-hyphen wraps
    normalized = re.sub(r'[\u00ad]\s*\n\s*', '', normalized)
    normalized = normalized.replace('\u00ad', '')

    # Rejoin line-end hyphenated words (e.g. 'infor-\n mation' or 'schedul-\ning')
    normalized = re.sub(r'([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})', r'\1\2', normalized)

    # Split by paragraph boundaries (double newlines or lines with only spaces)
    paragraphs = re.split(r'\n\s*\n', normalized)
    cleaned_paras: List[str] = []

    for para in paragraphs:
        # Lines inside a single paragraph are soft-wrapped visual lines
        lines = [line.strip() for line in para.split('\n')]
        non_empty_lines = [l for l in lines if l]
        if non_empty_lines:
            para_text = " ".join(non_empty_lines)
            # Collapse multiple spaces or tabs into a single space
            para_text = re.sub(r'[ \t]+', ' ', para_text).strip()
            if para_text:
                cleaned_paras.append(para_text)

    return "\n\n".join(cleaned_paras)


def extract_text_from_pdf(file_path: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract text from a PDF file page-by-page using PyMuPDF with block-based layout extraction.
    
    Uses block-level extraction to respect column boundaries, natural reading order,
    and paragraph structure, while cleaning broken line-end hyphens and whitespace.
    
    Returns:
        (full_text, pages_data)
        where pages_data is a list of dicts: [{'page': 1, 'text': '...'}, ...]
    
    Raises:
        DocumentExtractionError if the PDF is missing, empty, or contains no extractable text
        (e.g., scanned documents without an OCR layer).
    """
    if not os.path.exists(file_path):
        raise DocumentExtractionError(f"File not found: {file_path}")

    try:
        doc = pymupdf.open(file_path)
    except Exception as e:
        import gc
        gc.collect()
        raise DocumentExtractionError(f"Failed to open PDF document: {str(e)}")

    if len(doc) == 0:
        doc.close()
        raise DocumentExtractionError("The uploaded PDF has 0 pages.")

    pages_data: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        # Extract layout blocks: list of (x0, y0, x1, y1, text, block_no, block_type)
        # block_type == 0 is text (1 is image/raster)
        blocks = page.get_text("blocks")
        cleaned_blocks: List[str] = []

        for b in blocks:
            # Check for text block (type == 0)
            if len(b) >= 7 and b[6] == 0:
                raw_block_text = b[4]
                cleaned = clean_pdf_block_text(raw_block_text)
                if cleaned:
                    cleaned_blocks.append(cleaned)
            elif len(b) < 7:
                # Fallback if block tuple does not have standard length
                raw_block_text = b[4] if len(b) > 4 else ""
                cleaned = clean_pdf_block_text(raw_block_text)
                if cleaned:
                    cleaned_blocks.append(cleaned)

        page_text = "\n\n".join(cleaned_blocks).strip()
        pages_data.append({
            "page": page_idx + 1,
            "text": page_text
        })
        if page_text:
            full_text_parts.append(page_text)

    doc.close()

    full_text = "\n\n".join(full_text_parts).strip()

    # If all pages have empty text, it is likely a scanned PDF or blank
    if not full_text:
        raise DocumentExtractionError(
            "This PDF contains no extractable text. Scanned PDFs (image-only) are not supported "
            "as this system does not use OCR."
        )

    return full_text, pages_data


def clean_txt_content(content: str) -> str:
    """
    Normalize text file content:
    1. Strip leading UTF-8 BOM character (\\ufeff) if present.
    2. Normalize Unicode characters (NFKC).
    3. Normalize Windows line endings (\\r\\n / \\r -> \\n).
    4. Replace non-breaking spaces (\\u00a0) with standard space.
    5. Preserve meaningful paragraph boundaries while cleaning whitespace.
    """
    if not content:
        return ""

    # Strip leading BOM
    cleaned = content.lstrip('\ufeff')

    # Normalize Unicode
    cleaned = unicodedata.normalize('NFKC', cleaned)

    # Standardize line breaks
    cleaned = cleaned.replace('\r\n', '\n').replace('\r', '\n')

    # Replace non-breaking space
    cleaned = cleaned.replace('\u00a0', ' ')

    # Split paragraphs by double newlines
    paragraphs = re.split(r'\n\s*\n', cleaned)
    cleaned_paras: List[str] = []

    for para in paragraphs:
        lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in para.split('\n')]
        non_empty = [l for l in lines if l]
        if non_empty:
            para_text = "\n".join(non_empty)
            if para_text:
                cleaned_paras.append(para_text)

    return "\n\n".join(cleaned_paras).strip()


def extract_text_from_txt(file_path: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract text from a plain text (.txt) file with robust multi-encoding detection:
    - UTF-8 with BOM (utf-8-sig)
    - Standard UTF-8
    - UTF-16 (LE / BE)
    - Charset-normalizer automatic detection
    - Legacy fallbacks: CP1252, Latin-1, and UTF-8 with replacement
    
    Returns:
        (full_text, []) - TXT files have no page numbers, so pages_data is empty.
    
    Raises:
        DocumentExtractionError if the file cannot be read or is empty.
    """
    if not os.path.exists(file_path):
        raise DocumentExtractionError(f"File not found: {file_path}")

    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
    except Exception as e:
        raise DocumentExtractionError(f"Unable to read text file: {str(e)}")

    if not raw_bytes or not raw_bytes.strip():
        raise DocumentExtractionError("The uploaded text file is empty.")

    content = ""

    # 1. Check for UTF-8 BOM signature
    if raw_bytes.startswith(b'\xef\xbb\xbf'):
        try:
            content = raw_bytes.decode('utf-8-sig')
        except Exception:
            pass

    # 2. Check for UTF-16 BOM signature
    if not content and (raw_bytes.startswith(b'\xff\xfe') or raw_bytes.startswith(b'\xfe\xff')):
        try:
            content = raw_bytes.decode('utf-16')
        except Exception:
            pass

    # 3. Standard UTF-8
    if not content:
        try:
            content = raw_bytes.decode('utf-8')
        except UnicodeDecodeError:
            pass

    # 4. Automatic encoding detection via charset-normalizer (if installed)
    if not content and charset_normalizer is not None:
        try:
            matches = charset_normalizer.from_bytes(raw_bytes)
            best_match = matches.best()
            if best_match is not None:
                content = str(best_match)
        except Exception:
            pass

    # 5. Common legacy fallbacks: CP1252 (Windows-1252) and Latin-1 (ISO-8859-1)
    if not content:
        for enc in ['cp1252', 'latin-1']:
            try:
                content = raw_bytes.decode(enc)
                break
            except Exception:
                pass

    # 6. Final safety fallback
    if not content:
        content = raw_bytes.decode('utf-8', errors='replace')

    clean_content = clean_txt_content(content)
    if not clean_content:
        raise DocumentExtractionError("The uploaded text file is empty.")

    return clean_content, []


def extract_document_text(file_path: str, file_type: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Dispatcher to extract text based on file type ('pdf' or 'txt').
    """
    ext = file_type.lower().lstrip(".")
    if ext == "pdf":
        return extract_text_from_pdf(file_path)
    elif ext == "txt":
        return extract_text_from_txt(file_path)
    else:
        raise DocumentExtractionError(f"Unsupported file type: .{ext}. Only PDF and TXT are supported.")
