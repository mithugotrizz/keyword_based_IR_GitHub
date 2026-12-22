"""
Stage 6.1 Security Hardening Tests: /view-pdf/<int:id> Path Traversal and Containment

Tests verify:
1. Normal valid PDF access with inline Content-Disposition and #page=N browser fragment support.
2. Missing document ID (404 without leaking server paths).
3. Missing physical PDF file (404 without leaking server paths).
4. TXT document passed to PDF route (redirect with flash message).
5. Stored filename containing '../' path traversal explicitly rejected (not silently stripped).
6. Stored filename containing '..\\' path traversal explicitly rejected.
7. Resolved path outside upload directory rejected (404).
8. Sibling directory sharing the upload directory string prefix (e.g. 'uploads_sibling') rejected.
9. Directory request rejected (os.path.isfile check).
10. No filesystem paths exposed in error responses.
11. Inline streaming preserves the exact bytes of the uploaded PDF.
"""

import os
import io
import shutil
import tempfile
import pytest
import fitz

from app import app
from database.db import init_db, add_document, get_document_by_id


def create_minimal_pdf(file_path: str, pages_text: list[str]) -> None:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(file_path)
    doc.close()


@pytest.fixture
def temp_security_client():
    """Isolated Flask test client with temporary upload folder and database."""
    temp_dir = tempfile.mkdtemp(prefix="smart_notes_sec_test_")
    db_path = os.path.join(temp_dir, "test_sec.db")
    uploads_dir = os.path.join(temp_dir, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    init_db(db_path)

    import database.db
    orig_db_path = database.db.DEFAULT_DB_PATH
    orig_upload_folder = app.config.get("UPLOAD_FOLDER")

    database.db.DEFAULT_DB_PATH = db_path
    app.config["UPLOAD_FOLDER"] = uploads_dir
    app.config["TESTING"] = True

    # Create a valid test PDF
    pdf_filename = "valid_sample.pdf"
    pdf_path = os.path.join(uploads_dir, pdf_filename)
    create_minimal_pdf(pdf_path, ["Page 1 content", "Page 2 content"])

    # Create a valid test TXT
    txt_filename = "valid_sample.txt"
    txt_path = os.path.join(uploads_dir, txt_filename)
    with open(txt_path, "wb") as f:
        f.write(b"Plain text sample content.")

    # Register valid PDF
    pdf_id = add_document(
        filename=pdf_filename,
        original_filename="Operating_Systems.pdf",
        file_type="pdf",
        file_size=os.path.getsize(pdf_path),
        extracted_text="Page 1 content\n\nPage 2 content",
        pages_json='[{"page": 1, "text": "Page 1 content"}, {"page": 2, "text": "Page 2 content"}]',
        db_path=db_path
    )

    # Register valid TXT
    txt_id = add_document(
        filename=txt_filename,
        original_filename="Lecture_Notes.txt",
        file_type="txt",
        file_size=os.path.getsize(txt_path),
        extracted_text="Plain text sample content.",
        pages_json="",
        db_path=db_path
    )

    with app.test_client() as client:
        yield client, db_path, uploads_dir, temp_dir, pdf_id, txt_id

    # Teardown
    database.db.DEFAULT_DB_PATH = orig_db_path
    app.config["UPLOAD_FOLDER"] = orig_upload_folder
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestPDFRouteSecurityHardening:
    """Tests covering security hardening of /view-pdf/<int:id>."""

    def test_normal_valid_pdf_access(self, temp_security_client):
        """Normal valid PDF document streams inline with correct mimetype and download name."""
        client, _, _, _, pdf_id, _ = temp_security_client
        res = client.get(f"/view-pdf/{pdf_id}")

        assert res.status_code == 200
        assert res.headers["Content-Type"] == "application/pdf"
        assert "inline" in res.headers.get("Content-Disposition", "")
        assert "Operating_Systems.pdf" in res.headers.get("Content-Disposition", "")
        assert res.data.startswith(b"%PDF")

    def test_missing_document_id(self, temp_security_client):
        """Non-existent document ID safely returns 404 without leaking server paths."""
        client, _, _, _, _, _ = temp_security_client
        res = client.get("/view-pdf/999999")

        assert res.status_code == 404
        html = res.data.decode("utf-8")
        assert "uploads" not in html.lower()
        assert "C:\\" not in html
        assert "D:\\" not in html

    def test_missing_physical_pdf_file(self, temp_security_client):
        """When database has a record but the file is missing from disk, return 404 safely."""
        client, db_path, _, _, _, _ = temp_security_client
        ghost_id = add_document(
            filename="missing_on_disk.pdf",
            original_filename="missing_on_disk.pdf",
            file_type="pdf",
            file_size=500,
            extracted_text="Missing file text",
            db_path=db_path
        )
        res = client.get(f"/view-pdf/{ghost_id}")
        assert res.status_code == 404
        html = res.data.decode("utf-8")
        assert "uploads" not in html.lower()

    def test_txt_document_passed_to_pdf_route(self, temp_security_client):
        """Passing a TXT document ID redirects to document detail with a flash notice."""
        client, _, _, _, _, txt_id = temp_security_client
        res = client.get(f"/view-pdf/{txt_id}", follow_redirects=True)

        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "PDF viewer is only available for PDF documents." in html

    def test_stored_filename_dot_dot_slash_traversal_explicitly_rejected(self, temp_security_client):
        """
        Stored filename containing '../' must be explicitly rejected.
        It must NOT be silently stripped by os.path.basename() into a bare filename.
        """
        client, db_path, uploads_dir, _, _, _ = temp_security_client

        # Create a file in uploads that matches the basename of the traversal attack
        shadow_file = os.path.join(uploads_dir, "shadow.pdf")
        create_minimal_pdf(shadow_file, ["Shadow PDF content"])

        # Insert a document whose stored filename is a path traversal attempt targeting shadow.pdf
        traversal_id = add_document(
            filename="../../uploads/shadow.pdf",
            original_filename="shadow.pdf",
            file_type="pdf",
            file_size=os.path.getsize(shadow_file),
            extracted_text="Shadow text",
            db_path=db_path
        )

        res = client.get(f"/view-pdf/{traversal_id}")
        # Must be rejected (404), NOT served by stripping directory with basename()
        assert res.status_code == 404

    def test_stored_filename_dot_dot_backslash_traversal_explicitly_rejected(self, temp_security_client):
        """
        Stored filename containing '..\\' must be explicitly rejected.
        """
        client, db_path, uploads_dir, _, _, _ = temp_security_client

        shadow_win = os.path.join(uploads_dir, "win_shadow.pdf")
        create_minimal_pdf(shadow_win, ["Windows shadow"])

        traversal_id = add_document(
            filename="..\\..\\uploads\\win_shadow.pdf",
            original_filename="win_shadow.pdf",
            file_type="pdf",
            file_size=os.path.getsize(shadow_win),
            extracted_text="Windows shadow text",
            db_path=db_path
        )

        res = client.get(f"/view-pdf/{traversal_id}")
        assert res.status_code == 404

    def test_resolved_path_outside_upload_directory_rejected(self, temp_security_client):
        """A stored filename pointing outside uploads directory is rejected."""
        client, db_path, _, temp_dir, _, _ = temp_security_client

        # Create a secret file outside the uploads directory (in temp_dir)
        secret_file = os.path.join(temp_dir, "secret.pdf")
        create_minimal_pdf(secret_file, ["Top secret confidential data"])

        outside_id = add_document(
            filename="../secret.pdf",
            original_filename="secret.pdf",
            file_type="pdf",
            file_size=os.path.getsize(secret_file),
            extracted_text="Secret text",
            db_path=db_path
        )

        res = client.get(f"/view-pdf/{outside_id}")
        assert res.status_code == 404
        assert b"Top secret" not in res.data

    def test_sibling_directory_sharing_prefix_rejected(self, temp_security_client):
        """
        Crucial check for startswith() prefix confusion:
        A sibling directory whose name shares the upload directory's prefix (e.g. 'uploads_sibling')
        must be rejected by canonical containment validation (os.path.commonpath).
        """
        client, db_path, uploads_dir, temp_dir, _, _ = temp_security_client

        # Create sibling directory sharing prefix: e.g. <temp>/uploads_sibling
        sibling_dir = uploads_dir + "_sibling"
        os.makedirs(sibling_dir, exist_ok=True)
        sibling_pdf = os.path.join(sibling_dir, "sibling_secret.pdf")
        create_minimal_pdf(sibling_pdf, ["Sibling secret content"])

        # Confirm that naive startswith WOULD have suffered prefix confusion:
        assert sibling_pdf.startswith(uploads_dir)

        # Confirm that commonpath correctly rejects containment:
        u_real = os.path.realpath(uploads_dir)
        s_real = os.path.realpath(sibling_pdf)
        assert os.path.commonpath([u_real, s_real]) != u_real

        # In DB, register document attempting to access this sibling file
        sibling_id = add_document(
            filename="../uploads_sibling/sibling_secret.pdf",
            original_filename="sibling_secret.pdf",
            file_type="pdf",
            file_size=os.path.getsize(sibling_pdf),
            extracted_text="Sibling text",
            db_path=db_path
        )

        res = client.get(f"/view-pdf/{sibling_id}")
        assert res.status_code == 404
        assert b"Sibling secret" not in res.data

    def test_directory_instead_of_file_rejected(self, temp_security_client):
        """Requesting a target that is a directory rather than a file is rejected safely."""
        client, db_path, uploads_dir, _, _, _ = temp_security_client

        # Create a directory named folder.pdf inside uploads
        folder_path = os.path.join(uploads_dir, "folder.pdf")
        os.makedirs(folder_path, exist_ok=True)

        dir_id = add_document(
            filename="folder.pdf",
            original_filename="folder.pdf",
            file_type="pdf",
            file_size=0,
            extracted_text="Dir text",
            db_path=db_path
        )

        res = client.get(f"/view-pdf/{dir_id}")
        assert res.status_code == 404

    def test_no_server_paths_leaked_in_error_messages(self, temp_security_client):
        """All error responses from /view-pdf/<id> must not leak physical directory paths."""
        client, db_path, uploads_dir, _, _, _ = temp_security_client

        error_queries = [
            "/view-pdf/999999",
            "/view-pdf/-1"
        ]
        for url in error_queries:
            res = client.get(url)
            html = res.data.decode("utf-8")
            assert uploads_dir not in html
            assert "C:\\Users" not in html
            assert "D:\\" not in html


def test_pdf_stream_preserves_file_contents(temp_security_client):
    """Compare the inline response with the original temporary PDF."""
    client, db_path, uploads_dir, _, pdf_id, _ = temp_security_client
    document = get_document_by_id(pdf_id, db_path=db_path)
    with open(os.path.join(uploads_dir, document["filename"]), "rb") as pdf:
        expected = pdf.read()

    with client.get(f"/view-pdf/{pdf_id}") as response:
        assert response.status_code == 200
        assert response.mimetype == "application/pdf"
        disposition = response.headers["Content-Disposition"]
        assert "inline" in disposition
        assert document["original_filename"] in disposition
        assert response.data == expected
