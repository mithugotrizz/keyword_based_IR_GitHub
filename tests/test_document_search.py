"""
Automated test suite for Smart Document Search and Information Retrieval System.
Tests PDF extraction, TXT extraction, invalid file rejection, empty PDF handling,
max 5 document limit, TF ranking, page numbers in search results, and document deletion.
Uses an isolated temporary SQLite database and temporary upload folder.
"""

import os
import io
import json
import tempfile
import pytest
import pymupdf

from database.db import (
    init_db,
    add_document,
    get_document_by_id,
    get_all_documents,
    get_documents_count,
    delete_document
)
from search.extractor import (
    extract_document_text,
    extract_text_from_pdf,
    extract_text_from_txt,
    DocumentExtractionError
)
from search.indexing import InvertedIndex
from search.retrieval import search_documents
from app import app, inverted_index


def create_dummy_pdf(file_path: str, pages_text: list) -> str:
    """Helper to generate a real PDF file with specified text on each page."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((50, 72), text)
    doc.save(file_path)
    doc.close()
    return file_path


def create_dummy_txt(file_path: str, text: str) -> str:
    """Helper to generate a plain text file."""
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)
    return file_path


# ==========================================
# 1. Text Extraction Tests
# ==========================================

def test_extract_text_from_pdf(tmp_path):
    pdf_path = str(tmp_path / "sample_os.pdf")
    create_dummy_pdf(pdf_path, [
        "Operating System kernel controls CPU process scheduling.",
        "Virtual memory paging resolves page faults."
    ])

    full_text, pages = extract_text_from_pdf(pdf_path)

    assert "Operating System" in full_text
    assert "Virtual memory" in full_text
    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert "process scheduling" in pages[0]["text"]
    assert pages[1]["page"] == 2
    assert "Virtual memory" in pages[1]["text"]


def test_extract_text_from_txt(tmp_path):
    txt_path = str(tmp_path / "sample_dbms.txt")
    create_dummy_txt(txt_path, "A Database Management System ensures ACID transaction reliability.")

    full_text, pages = extract_text_from_txt(txt_path)

    assert "Database Management System" in full_text
    assert "ACID" in full_text
    assert pages == []  # TXT files have no page numbers


def test_extract_empty_pdf_rejected(tmp_path):
    """Empty or scanned image-only PDF with 0 extractable text must raise DocumentExtractionError."""
    empty_pdf_path = str(tmp_path / "blank.pdf")
    create_dummy_pdf(empty_pdf_path, [""])  # Blank page with no text

    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_text_from_pdf(empty_pdf_path)

    assert "contains no extractable text" in str(exc_info.value)
    assert "Scanned PDFs" in str(exc_info.value)


def test_extract_empty_txt_rejected(tmp_path):
    empty_txt_path = str(tmp_path / "empty.txt")
    create_dummy_txt(empty_txt_path, "   \n\t  ")

    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_text_from_txt(empty_txt_path)

    assert "text file is empty" in str(exc_info.value)


def test_extract_unsupported_file_type(tmp_path):
    unsupported_path = str(tmp_path / "script.py")
    create_dummy_txt(unsupported_path, "print('hello')")

    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_document_text(unsupported_path, "py")

    assert "Unsupported file type" in str(exc_info.value)


# ==========================================
# 2. Database CRUD Tests
# ==========================================

def test_database_crud(tmp_path):
    db_path = str(tmp_path / "test_docs.db")
    init_db(db_path)

    assert get_documents_count(db_path) == 0

    # Add document
    doc_id = add_document(
        filename="stored_os.pdf",
        original_filename="Operating_Systems.pdf",
        file_type="pdf",
        file_size=2048,
        extracted_text="Kernel CPU scheduling and virtual memory.",
        pages_json=json.dumps([{"page": 1, "text": "Kernel CPU scheduling."}]),
        db_path=db_path
    )
    assert doc_id > 0
    assert get_documents_count(db_path) == 1

    # View document
    doc = get_document_by_id(doc_id, db_path)
    assert doc["original_filename"] == "Operating_Systems.pdf"
    assert doc["file_type"] == "pdf"
    assert len(doc["pages"]) == 1
    assert doc["pages"][0]["page"] == 1

    # Delete document
    deleted_doc = delete_document(doc_id, db_path)
    assert deleted_doc is not None
    assert get_documents_count(db_path) == 0
    assert get_document_by_id(doc_id, db_path) is None


# ==========================================
# 3. Search & Page Number Tests
# ==========================================

def test_search_pdf_with_page_number():
    """
    Search must detect the exact page number where the matching term appears in a PDF.
    """
    docs = [
        {
            "id": 1,
            "original_filename": "Operating_Systems.pdf",
            "file_type": "pdf",
            "file_size": 4096,
            "extracted_text": "Page 1: Process scheduling.\n\nPage 2: Virtual memory and paging algorithms.",
            "pages": [
                {"page": 1, "text": "Process scheduling and thread execution."},
                {"page": 2, "text": "Virtual memory and paging algorithms resolve page faults."}
            ]
        }
    ]

    index = InvertedIndex()
    index.build_from_documents(docs)
    lookup = {1: docs[0]}

    # Query for term on Page 2
    res = search_documents("virtual memory", index, lookup)
    assert res["total_results"] == 1
    result_item = res["results"][0]
    assert result_item["id"] == 1
    assert result_item["file_type"] == "pdf"
    assert result_item["page_number"] == 2
    assert "virtual" in result_item["matching_keywords"]
    assert "memory" in result_item["matching_keywords"]
    assert '<mark class="search-highlight">Virtual</mark>' in result_item["excerpt"]


def test_search_txt_without_page_number():
    """
    For TXT files, page_number must be None.
    """
    docs = [
        {
            "id": 2,
            "original_filename": "DBMS_Notes.txt",
            "file_type": "txt",
            "file_size": 1024,
            "extracted_text": "Relational database tables execute SQL queries.",
            "pages": []  # Plain text has no pages
        }
    ]

    index = InvertedIndex()
    index.build_from_documents(docs)
    lookup = {2: docs[0]}

    res = search_documents("database", index, lookup)
    assert res["total_results"] == 1
    result_item = res["results"][0]
    assert result_item["file_type"] == "txt"
    assert result_item["page_number"] is None
    assert "database" in result_item["matching_keywords"]


def test_search_ranking_by_term_frequency():
    """
    A document with more matching term occurrences must achieve a higher relevance score.
    """
    docs = [
        {
            "id": 1,
            "original_filename": "DBMS_Guide.pdf",
            "file_type": "pdf",
            "file_size": 2048,
            "extracted_text": "A database is managed by a database engine using database queries.",
            "pages": [{"page": 1, "text": "A database is managed by a database engine using database queries."}]
        },
        {
            "id": 2,
            "original_filename": "General_Notes.txt",
            "file_type": "txt",
            "file_size": 1024,
            "extracted_text": "This note briefly mentions the word database once.",
            "pages": []
        }
    ]

    index = InvertedIndex()
    index.build_from_documents(docs)
    lookup = {d["id"]: d for d in docs}

    res = search_documents("database", index, lookup)
    assert res["total_results"] == 2
    assert res["results"][0]["id"] == 1  # DBMS_Guide has 3 occurrences -> higher score
    assert res["results"][1]["id"] == 2  # General_Notes has 1 occurrence
    assert res["results"][0]["score"] > res["results"][1]["score"]


# ==========================================
# 4. Flask Application Web Route Tests
# ==========================================

@pytest.fixture
def client(tmp_path, monkeypatch):
    """Flask test client configured with isolated database and upload directories."""
    test_db = str(tmp_path / "test_app_docs.db")
    test_uploads = str(tmp_path / "test_uploads")
    os.makedirs(test_uploads, exist_ok=True)

    init_db(test_db)

    # Monkeypatch paths
    monkeypatch.setattr("database.db.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("app.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("app.UPLOAD_FOLDER", test_uploads)
    app.config["UPLOAD_FOLDER"] = test_uploads

    # Clear inverted index
    inverted_index.clear()
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


def test_flask_dashboard_empty(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Document Information Retrieval System" in res.data
    assert b"0 / 5" in res.data


def test_flask_upload_valid_pdf(client, tmp_path):
    pdf_path = str(tmp_path / "upload_test.pdf")
    create_dummy_pdf(pdf_path, ["Computer Networks and packet routing protocols."])

    with open(pdf_path, "rb") as f:
        res = client.post(
            "/upload",
            data={"document": (io.BytesIO(f.read()), "upload_test.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True
        )

    assert res.status_code == 200
    assert b"upload_test.pdf" in res.data
    assert b"uploaded and indexed successfully" in res.data
    assert b"1 / 5" in res.data


def test_flask_upload_valid_txt(client):
    txt_bytes = b"Data structures like Binary Search Trees and Hash Maps."
    res = client.post(
        "/upload",
        data={"document": (io.BytesIO(txt_bytes), "algorithms.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res.status_code == 200
    assert b"algorithms.txt" in res.data
    assert b"uploaded and indexed successfully" in res.data


def test_flask_upload_invalid_file_rejected(client):
    """Executable and arbitrary files like .exe or .py must be rejected."""
    exe_bytes = b"MZ executable binary data"
    res = client.post(
        "/upload",
        data={"document": (io.BytesIO(exe_bytes), "malicious.exe")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res.status_code == 200
    assert b"Invalid file type" in res.data
    assert get_documents_count() == 0


def test_flask_upload_empty_pdf_rejected(client, tmp_path):
    """Empty PDF with 0 extractable text must be rejected with clear message."""
    blank_pdf = str(tmp_path / "blank_scanned.pdf")
    create_dummy_pdf(blank_pdf, [""])  # No text

    with open(blank_pdf, "rb") as f:
        res = client.post(
            "/upload",
            data={"document": (io.BytesIO(f.read()), "blank_scanned.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True
        )

    assert res.status_code == 200
    assert b"contains no extractable text" in res.data
    assert b"Scanned PDFs" in res.data


def test_flask_upload_corrupted_pdf_rejected_without_server_error(client):
    """Corrupted PDF bytes must be rejected gracefully with error message, not crash with WinError 32."""
    corrupted_bytes = b"%PDF-1.4\nCorrupt header and broken body\x00\xff"
    res = client.post(
        "/upload",
        data={"document": (io.BytesIO(corrupted_bytes), "corrupt.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res.status_code == 200
    assert b"Failed to open PDF document" in res.data
    assert get_documents_count() == 0


def test_flask_upload_max_limit_5(client, tmp_path):
    """Uploading more than 5 documents must be rejected."""
    # Upload 5 documents
    for i in range(1, 6):
        txt_bytes = f"Document content number {i}".encode("utf-8")
        res = client.post(
            "/upload",
            data={"document": (io.BytesIO(txt_bytes), f"doc_{i}.txt")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        assert res.status_code == 200

    assert get_documents_count() == 5

    # 6th upload attempt must be rejected
    sixth_bytes = b"Document content number 6"
    res_sixth = client.post(
        "/upload",
        data={"document": (io.BytesIO(sixth_bytes), "doc_6.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res_sixth.status_code == 200
    assert b"Maximum document limit (5) reached" in res_sixth.data
    assert get_documents_count() == 5


def test_flask_document_deletion(client, tmp_path):
    # Upload a document
    txt_bytes = b"This document will be deleted."
    client.post(
        "/upload",
        data={"document": (io.BytesIO(txt_bytes), "to_delete.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )

    docs = get_all_documents()
    assert len(docs) == 1
    doc_id = docs[0]["id"]

    # Delete the document
    del_res = client.post(f"/delete/{doc_id}", follow_redirects=True)
    assert del_res.status_code == 200
    assert b"has been deleted" in del_res.data
    assert get_documents_count() == 0

    # Search should now return 0 results
    search_res = client.get("/search?q=deleted")
    assert search_res.status_code == 200
    assert b"repository is currently empty" in search_res.data or b"No matching documents" in search_res.data


def test_flask_search_endpoint(client, tmp_path):
    # Upload sample PDF
    pdf_path = str(tmp_path / "os_virtual_mem.pdf")
    create_dummy_pdf(pdf_path, [
        "Operating System kernel controls process scheduling.",
        "Virtual memory paging resolves page faults."
    ])

    with open(pdf_path, "rb") as f:
        client.post(
            "/upload",
            data={"document": (io.BytesIO(f.read()), "os_virtual_mem.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True
        )

    # Search for "virtual memory"
    search_res = client.get("/search?q=virtual+memory")
    assert search_res.status_code == 200
    assert b"os_virtual_mem.pdf" in search_res.data
    assert b"Page 2" in search_res.data
    assert b"Score:" in search_res.data

    # Search for non-matching term
    no_match = client.get("/search?q=quantum+blockchain")
    assert no_match.status_code == 200
    assert b"No matching documents found" in no_match.data
