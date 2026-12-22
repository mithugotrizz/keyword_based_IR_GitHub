"""
Automated test suite for Stage 1: Advanced Document Extraction and Text Preprocessing.
Tests:
- PDF extraction with block layout and line-end de-hyphenation.
- TXT extraction with UTF-8 BOM, UTF-16, CP1252, Latin-1, and Windows CRLF normalization.
- Paragraph boundary preservation across both PDF and TXT.
- Rejection of empty/scanned PDFs and whitespace-only files without OCR.
- Technical term preservation (TCP/IP, HTTP/2, C++, C#, .NET, v2.0).
- Unicode characters and mathematical symbol handling (α, β, π, ∑, ≤, ≥, ±).
- Pure-Python Porter Stemming implementation and protection of technical terms.
- Query/document preprocessing rule consistency.
"""

import os
import tempfile
import pytest
import pymupdf

from search.extractor import (
    extract_text_from_pdf,
    extract_text_from_txt,
    extract_document_text,
    DocumentExtractionError
)
from search.preprocessing import (
    preprocess_text,
    preprocess_and_stem,
    porter_stem,
    stem_word,
    stem_tokens,
    remove_punctuation_and_special,
    to_lowercase,
    tokenize,
    remove_stopwords
)
from search.retrieval import highlight_terms, generate_excerpt


def create_test_pdf(file_path: str, pages_content: list) -> str:
    """Helper to create a PDF with specified text lines or paragraphs per page."""
    doc = pymupdf.open()
    for content in pages_content:
        page = doc.new_page()
        if content:
            page.insert_text((50, 72), content)
    doc.save(file_path)
    doc.close()
    return file_path


# ============================================================================
# 1. TXT Multi-Encoding & Normalization Tests
# ============================================================================

def test_extract_txt_utf8_bom(tmp_path):
    """TXT files encoded in UTF-8 with BOM must be extracted with BOM stripped."""
    file_path = str(tmp_path / "utf8_bom.txt")
    text_content = "This document contains UTF-8 BOM.\nSecond line of educational notes."
    with open(file_path, "wb") as f:
        f.write(text_content.encode("utf-8-sig"))

    extracted, pages = extract_text_from_txt(file_path)
    assert not extracted.startswith("\ufeff")
    assert "UTF-8 BOM" in extracted
    assert "Second line" in extracted
    assert pages == []


def test_extract_txt_utf16(tmp_path):
    """TXT files encoded in UTF-16 must be detected and extracted cleanly."""
    file_path = str(tmp_path / "utf16_document.txt")
    text_content = "Computer Architecture Notes\nStored using UTF-16 encoding."
    with open(file_path, "wb") as f:
        f.write(text_content.encode("utf-16"))

    extracted, _ = extract_text_from_txt(file_path)
    assert "Computer Architecture Notes" in extracted
    assert "UTF-16 encoding" in extracted


def test_extract_txt_cp1252_and_latin1(tmp_path):
    """TXT files with Windows-1252 / Latin-1 quotes and accented characters."""
    file_path = str(tmp_path / "cp1252_document.txt")
    # Contains Windows-1252 smart quotes and accented letters
    text_content = "Café résumé — “Operating Systems & Network Architecture”."
    with open(file_path, "wb") as f:
        f.write(text_content.encode("cp1252"))

    extracted, _ = extract_text_from_txt(file_path)
    assert "Café" in extracted or "Cafe" in extracted
    assert "Operating Systems" in extracted


def test_extract_txt_windows_crlf_and_paragraphs(tmp_path):
    """TXT files with Windows CRLF (\\r\\n) and irregular whitespace must be normalized."""
    file_path = str(tmp_path / "windows_crlf.txt")
    raw_content = (
        "Paragraph 1 line 1   \r\n"
        "Paragraph 1 line 2\r\n\r\n"
        "Paragraph 2 line 1\t\t\r\n"
        "Paragraph 2 line 2\r\n"
    )
    with open(file_path, "wb") as f:
        f.write(raw_content.encode("utf-8"))

    extracted, _ = extract_text_from_txt(file_path)
    assert "\r" not in extracted
    # Double newline indicates preserved paragraph break
    assert "\n\n" in extracted
    assert "Paragraph 1 line 1" in extracted
    assert "Paragraph 2 line 2" in extracted


def test_extract_txt_empty_and_whitespace_rejected(tmp_path):
    """Zero-byte or whitespace-only text files must raise DocumentExtractionError."""
    empty_file = str(tmp_path / "empty.txt")
    with open(empty_file, "wb") as f:
        f.write(b"")

    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_text_from_txt(empty_file)
    assert "empty" in str(exc_info.value).lower()

    whitespace_file = str(tmp_path / "whitespace.txt")
    with open(whitespace_file, "wb") as f:
        f.write(b"   \r\n\t  \r\n  ")

    with pytest.raises(DocumentExtractionError):
        extract_text_from_txt(whitespace_file)


# ============================================================================
# 2. PDF Extraction & Line-End De-hyphenation Tests
# ============================================================================

def test_extract_pdf_broken_hyphenated_words(tmp_path):
    """PDF extraction must automatically rejoin words broken across lines by hyphens."""
    file_path = str(tmp_path / "hyphenated.pdf")
    # Text with broken words at line wraps
    page_text = (
        "Modern infor-\nmation retrieval systems optimize proc-\nesses for schedul-\ning."
    )
    create_test_pdf(file_path, [page_text])

    extracted, pages = extract_text_from_pdf(file_path)
    assert len(pages) == 1
    # Check that hyphenated line breaks were joined cleanly into complete words
    assert "information" in extracted
    assert "processes" in extracted
    assert "scheduling" in extracted
    assert "infor-\nmation" not in extracted


def test_extract_pdf_paragraph_preservation(tmp_path):
    """Paragraph breaks inside PDF blocks should be preserved with clean spacing."""
    file_path = str(tmp_path / "multi_para.pdf")
    page_text = (
        "First paragraph introducing database fundamentals.\n\n"
        "Second paragraph discussing ACID transaction guarantees."
    )
    create_test_pdf(file_path, [page_text])

    extracted, pages = extract_text_from_pdf(file_path)
    assert "First paragraph introducing database fundamentals." in extracted
    assert "Second paragraph discussing ACID transaction guarantees." in extracted
    assert "\n\n" in pages[0]["text"]


def test_extract_pdf_empty_and_scanned_rejected(tmp_path):
    """PDF with 0 pages or no extractable text must be rejected with appropriate errors."""
    blank_pdf = str(tmp_path / "blank.pdf")
    create_test_pdf(blank_pdf, ["", "   "])

    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_text_from_pdf(blank_pdf)
    assert "contains no extractable text" in str(exc_info.value)
    assert "Scanned PDFs" in str(exc_info.value)


# ============================================================================
# 3. Technical Terms & Unicode Preprocessing Tests
# ============================================================================

def test_preprocessing_technical_terms_preservation():
    """Technical terms (TCP/IP, HTTP/2, C++, C#, .NET, v2.0) must be preserved in preprocessing."""
    text = "We built a backend in C++ and C# with .NET supporting TCP/IP and HTTP/2 on v2.0."
    tokens = preprocess_text(text)

    assert "c++" in tokens
    assert "c#" in tokens
    assert ".net" in tokens
    assert "tcp/ip" in tokens
    assert "http/2" in tokens
    assert "v2.0" in tokens
    # Verify subparts of slash compound are also available for keyword lookup
    assert "tcp" in tokens
    assert "ip" in tokens


def test_preprocessing_unicode_and_mathematical_symbols():
    """Accented characters, Greek variables, and math symbols must be preserved."""
    text = "Calculation of formula: ∑ x_i ≤ α + β where π is 3.1415 and café is open."
    tokens = preprocess_text(text)

    assert "∑" in tokens
    assert "α" in tokens
    assert "β" in tokens
    assert "π" in tokens
    assert "≤" in tokens
    assert "café" in tokens
    assert "3.1415" in tokens


# ============================================================================
# 4. Porter Stemmer Tests
# ============================================================================

def test_porter_stemmer_standard_rules():
    """Verify standard Porter Stemmer morphology reduction on educational IR terms."""
    test_cases = [
        ("operating", "oper"),
        ("retrieval", "retriev"),
        ("processes", "process"),
        ("documents", "document"),
        ("connections", "connect"),
        ("scheduled", "schedul"),
        ("indexer", "index"),
        ("databases", "databas"),
        ("systems", "system"),
        ("networks", "network"),
        ("searching", "search"),
        ("computational", "comput")
    ]
    for word, expected_stem in test_cases:
        assert porter_stem(word) == expected_stem, f"Failed for {word}: expected {expected_stem}, got {porter_stem(word)}"


def test_porter_stemmer_protected_technical_terms():
    """Technical terms, version identifiers, and numbers must NEVER be altered by stemming."""
    protected = [
        "c++", "c#", ".net", "tcp/ip", "udp/ip", "http/2", "http/1.1",
        "v2.0", "v4", "v6", "2026", "3.10", "node.js"
    ]
    for term in protected:
        assert porter_stem(term) == term, f"Protected term {term} was stemmed to {porter_stem(term)}"


def test_stem_tokens_list():
    """stem_tokens should stem each token in a list while preserving protected terms."""
    tokens = ["operating", "systems", "tcp/ip", "v2.0", "retrieval"]
    stemmed = stem_tokens(tokens)
    assert stemmed == ["oper", "system", "tcp/ip", "v2.0", "retriev"]


def test_preprocess_and_stem_pipeline():
    """preprocess_and_stem must execute lowercase, cleaning, stopwords, and stemming in sequence."""
    text = "The operating systems are executing process scheduling and memory management."
    stemmed = preprocess_and_stem(text)

    assert "oper" in stemmed
    assert "system" in stemmed
    assert "execut" in stemmed
    assert "process" in stemmed
    assert "schedul" in stemmed
    assert "memori" in stemmed
    # Stopwords should have been filtered out
    assert "the" not in stemmed
    assert "are" not in stemmed
    assert "and" not in stemmed


def test_stemming_never_modifies_original_text():
    """Original extracted text string must remain untouched and unstemmed."""
    original_text = "Operating systems control process scheduling."
    text_copy = str(original_text)
    _ = preprocess_and_stem(original_text)
    assert original_text == text_copy
    assert "Operating systems control process scheduling." == original_text


# ============================================================================
# 5. Stage 1.5 Regression Tests: Bug Fixes and Stabilization
# ============================================================================

def test_bug1_technical_keyword_highlighting():
    """
    BUG 1 Fix: Symbol-aware boundary lookaround must correctly highlight
    technical terms ending in symbols (C++, C#, .NET, TCP/IP) in excerpts.
    """
    text = "We write high-performance systems in C++ and C# with .NET backends over TCP/IP and HTTP/2."
    terms = ["c++", "c#", ".net", "tcp/ip", "http/2"]
    highlighted = highlight_terms(text, terms)

    assert '<mark class="search-highlight">C++</mark>' in highlighted
    assert '<mark class="search-highlight">C#</mark>' in highlighted
    assert '<mark class="search-highlight">.NET</mark>' in highlighted
    assert '<mark class="search-highlight">TCP/IP</mark>' in highlighted
    assert '<mark class="search-highlight">HTTP/2</mark>' in highlighted


def test_bug1_highlight_term_boundary_safety():
    """
    BUG 1 Fix: Symbol-aware lookaround must NOT highlight terms inside larger words,
    and must preserve HTML safety.
    """
    # 'cat' should not match inside 'scatter' or 'category'
    text = "The cat ran through the scatter plot category."
    highlighted = highlight_terms(text, ["cat"])
    assert '<mark class="search-highlight">cat</mark>' in highlighted
    assert '<mark class="search-highlight">scatter</mark>' not in highlighted
    assert '<mark class="search-highlight">category</mark>' not in highlighted
    assert "scatter" in highlighted
    assert "category" in highlighted

    # HTML escaping preservation
    malicious = "<script>alert(1)</script> and C++"
    hl_malicious = highlight_terms(malicious, ["c++", "<script>"])
    assert "<script>" not in hl_malicious
    assert "&lt;script&gt;" in hl_malicious
    assert '<mark class="search-highlight">C++</mark>' in hl_malicious


def test_bug1_generate_excerpt_with_cpp():
    """
    BUG 1 Fix: generate_excerpt must produce valid highlight mark for C++.
    """
    content = "Modern database storage engines are predominantly implemented in C++ for predictable latency."
    excerpt = generate_excerpt(content, ["c++"])
    assert '<mark class="search-highlight">C++</mark>' in excerpt


def test_bug2_mathematical_underscore_tokenization():
    """
    BUG 2 Fix: LaTeX math expressions with underscores (e.g. ∑_{i=1}^n x_i)
    must produce clean math tokens ('∑') without unwanted merged underscores ('∑_').
    """
    latex_formula = "Formula: ∑_{i=1}^n x_i ≤ α + β where π is 3.14159."
    tokens = preprocess_text(latex_formula)

    assert "∑" in tokens
    assert "∑_" not in tokens
    assert "x_i" in tokens
    assert "≤" in tokens
    assert "α" in tokens
    assert "β" in tokens
    assert "π" in tokens


def test_bug2_math_and_identifier_coexistence():
    """
    BUG 2 Fix: Mathematical underscore separation must not damage valid
    variable identifiers or technical terms containing underscores.
    """
    text = "Integral ∫_0^1 f(x) dx ≠ 0 with doc_id, page_number, and user_session_id."
    tokens = preprocess_text(text)

    # Math operators clean
    assert "∫" in tokens
    assert "∫_" not in tokens
    assert "≠" in tokens

    # Identifiers with underscores preserved intact
    assert "doc_id" in tokens
    assert "page_number" in tokens
    assert "user_session_id" in tokens


def test_bug2_math_query_doc_consistency():
    """
    BUG 2 Fix: Ensure query preprocessing and document preprocessing produce
    consistent tokens for mathematical expressions.
    """
    doc_text = "The algorithm evaluates convergence criteria: ∑_{i=1}^n x_i ≤ 1.0."
    query = "∑ x_i"

    doc_tokens = preprocess_text(doc_text)
    query_tokens = preprocess_text(query)

    assert "∑" in query_tokens
    assert "x_i" in query_tokens
    # Query tokens must be a subset of document tokens
    assert all(t in doc_tokens for t in query_tokens)

