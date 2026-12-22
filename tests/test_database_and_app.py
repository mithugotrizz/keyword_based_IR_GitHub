"""
Integration tests for database/db.py and Flask app.py routes in the Document IR System.
Uses an isolated temporary database to ensure user's actual database is not touched.
"""

import os
import io
import tempfile
import pytest
from database.db import (
    init_db,
    add_document,
    get_document_by_id,
    get_all_documents,
    get_documents_count,
    delete_document,
    format_file_size
)
from app import app, inverted_index


@pytest.fixture
def temp_db():
    """Create a temporary SQLite database file for testing."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_database_document_crud(temp_db):
    assert get_documents_count(temp_db) == 0
    assert get_all_documents(temp_db) == []

    # 1. Add Document
    doc_id = add_document(
        filename="stored_os.txt",
        original_filename="Operating_System.txt",
        file_type="txt",
        file_size=1024,
        extracted_text="Kernel and CPU scheduling algorithms in an operating system.",
        db_path=temp_db
    )
    assert doc_id > 0
    assert get_documents_count(temp_db) == 1

    # 2. View Document
    doc = get_document_by_id(doc_id, temp_db)
    assert doc is not None
    assert doc["original_filename"] == "Operating_System.txt"
    assert doc["file_type"] == "txt"
    assert "Kernel" in doc["extracted_text"]

    # 3. Format file size
    assert format_file_size(500) == "500 B"
    assert format_file_size(2048) == "2.0 KB"

    # 4. Delete Document
    deleted_doc = delete_document(doc_id, temp_db)
    assert deleted_doc is not None
    assert get_documents_count(temp_db) == 0
    assert get_document_by_id(doc_id, temp_db) is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Flask test client using an isolated temporary database and clean upload folder."""
    test_db = str(tmp_path / "test_docs_app.db")
    test_uploads = str(tmp_path / "test_uploads_app")
    os.makedirs(test_uploads, exist_ok=True)

    init_db(test_db)

    # Monkeypatch DEFAULT_DB_PATH and UPLOAD_FOLDER
    monkeypatch.setattr("database.db.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("app.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("app.UPLOAD_FOLDER", test_uploads)
    app.config["UPLOAD_FOLDER"] = test_uploads

    # Clear inverted index for clean testing
    inverted_index.clear()

    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False

    with app.test_client() as client:
        yield client


def test_flask_dashboard_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Document Information Retrieval System" in response.data
    assert b"Uploaded Documents" in response.data


def test_flask_upload_validation_and_creation(client):
    # Validation: missing file in post
    res_no_file = client.post("/upload", data={}, follow_redirects=True)
    assert res_no_file.status_code == 200
    assert b"No file part provided" in res_no_file.data

    # Validation: empty filename
    res_empty_filename = client.post(
        "/upload",
        data={"document": (io.BytesIO(b""), "")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res_empty_filename.status_code == 200
    assert b"No file selected" in res_empty_filename.data

    # Successful creation
    txt_content = b"Arrays, Linked Lists, and Binary Search Trees."
    res_success = client.post(
        "/upload",
        data={"document": (io.BytesIO(txt_content), "Data_Structures.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert res_success.status_code == 200
    assert b"Data_Structures.txt" in res_success.data
    assert b"uploaded and indexed successfully" in res_success.data


def test_flask_view_and_404(client):
    # Upload document
    txt_content = b"Testing document view and 404 response."
    client.post(
        "/upload",
        data={"document": (io.BytesIO(txt_content), "view_test.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    docs = get_all_documents()
    doc_id = docs[0]["id"]

    # View existing document
    view_res = client.get(f"/document/{doc_id}")
    assert view_res.status_code == 200
    assert b"view_test.txt" in view_res.data
    assert b"Testing document view" in view_res.data

    # View nonexistent document
    res_404 = client.get("/document/99999")
    assert res_404.status_code == 404
    assert b"404" in res_404.data


def test_flask_delete_document(client):
    txt_content = b"This document will be deleted."
    client.post(
        "/upload",
        data={"document": (io.BytesIO(txt_content), "doc_to_delete.txt")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    docs = get_all_documents()
    doc_id = docs[0]["id"]

    del_res = client.post(f"/delete/{doc_id}", follow_redirects=True)
    assert del_res.status_code == 200
    assert b"has been deleted" in del_res.data


def test_flask_search_route(client):
    client.post(
        "/upload",
        data={
            "document": (
                io.BytesIO(b"Routing protocols and packet switching across computer networks."),
                "Computer_Networks.txt"
            )
        },
        content_type="multipart/form-data",
        follow_redirects=True
    )

    # Search for term
    search_res = client.get("/search?q=packet")
    assert search_res.status_code == 200
    assert b"Computer_Networks.txt" in search_res.data
    assert b"packet" in search_res.data

    # Search for non-matching term
    no_match_res = client.get("/search?q=quantum")
    assert no_match_res.status_code == 200
    assert b"No matching documents found" in no_match_res.data


def test_flask_load_samples_route(client):
    res = client.post("/load-samples", follow_redirects=True)
    assert res.status_code == 200
    assert b"Successfully loaded" in res.data
    assert get_documents_count() >= 1
