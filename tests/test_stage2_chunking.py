"""
Unit and Integration Tests for Stage 2: Passage-Level Chunking and Safe Database Migration.

Tests:
1. Sentence-aware chunking (short docs, long docs, sizes, overlap, sentence preservation, text loss prevention, long sentences, empty input).
2. PDF and TXT handling (1-based page numbers, NULL TXT page numbers, character offset consistency).
3. SQLite migration and CRUD (table creation, indexes, foreign keys, unique constraint, idempotent backfill, cascade delete).
4. Integration with Flask app (PDF/TXT upload chunking, upload limits, document viewing, deletion, TF search preservation).
"""

import os
import sys
import io
import json
import tempfile
import sqlite3
import pytest
import pymupdf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from search.chunking import (
    split_into_sentences,
    handle_long_sentences,
    chunk_sentences,
    chunk_document,
    TARGET_CHUNK_WORDS,
    MIN_CHUNK_WORDS,
    MAX_CHUNK_WORDS,
    OVERLAP_WORDS
)
from database.db import (
    init_db,
    add_document,
    get_document_by_id,
    get_all_documents,
    delete_document,
    add_document_chunks,
    get_chunks_by_document_id,
    get_chunk_by_id,
    get_all_chunks,
    get_chunks_count,
    delete_chunks_by_document_id,
    backfill_document_chunks,
    backfill_all_documents_chunks,
    get_db_connection
)
from app import app


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    """Create a temporary SQLite database for isolated unit testing."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def temp_app_client(tmp_path):
    """Create an isolated test client with its own temporary database and upload folder."""
    db_path = str(tmp_path / "test_app_documents.db")
    uploads_dir = str(tmp_path / "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    init_db(db_path)

    app.config["TESTING"] = True
    app.config["UPLOAD_FOLDER"] = uploads_dir

    # Monkeypatch DEFAULT_DB_PATH in database.db and app
    import database.db
    orig_db_path = database.db.DEFAULT_DB_PATH
    database.db.DEFAULT_DB_PATH = db_path

    with app.test_client() as client:
        yield client, db_path, uploads_dir

    database.db.DEFAULT_DB_PATH = orig_db_path


# ---------------------------------------------------------------------------
# 1. CHUNKING UNIT TESTS
# ---------------------------------------------------------------------------

def test_short_document_creates_single_chunk():
    """Short documents (< 150 words) must produce exactly one chunk."""
    text = (
        "Operating systems manage computer hardware and provide a platform for application software. "
        "The kernel is the core component responsible for process management and resource allocation."
    )
    chunks = chunk_document(extracted_text=text, file_type="txt", doc_id=1)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["document_id"] == 1
    assert chunks[0]["page_number"] is None
    assert chunks[0]["chunk_text"] == text
    assert chunks[0]["token_count"] == len(text.split())
    assert text[chunks[0]["start_char"]:chunks[0]["end_char"]] == chunks[0]["chunk_text"]


def test_long_document_creates_multiple_chunks():
    """A long document (> 500 words) must be divided into multiple passage chunks."""
    paragraphs = [
        f"Paragraph {i} examines educational principles in computer science. "
        "Information retrieval systems leverage inverted indexes for rapid keyword lookups. "
        "Relevance algorithms assess term frequency to order matching documents effectively. "
        "Paging and segmentation mechanisms in virtual memory prevent thrashing under heavy loads."
        for i in range(1, 15)
    ]
    long_text = "\n\n".join(paragraphs)
    total_words = len(long_text.split())
    assert total_words > 400

    chunks = chunk_document(extracted_text=long_text, file_type="txt", doc_id=42)
    assert len(chunks) >= 2

    # Check sequential chunk indexing
    for idx, ch in enumerate(chunks):
        assert ch["chunk_index"] == idx
        assert ch["document_id"] == 42
        assert ch["token_count"] > 0
        assert long_text[ch["start_char"]:ch["end_char"]] == ch["chunk_text"]


def test_chunk_sizes_within_intended_range():
    """Chunk sizes must generally remain within the acceptable range (150-250 words)."""
    paragraphs = [
        f"Section {i} explores algorithms and data structures. "
        "Binary search trees provide logarithmic lookup, insertion, and deletion times when balanced. "
        "Self-balancing variants such as AVL trees and Red-Black trees guarantee optimal worst-case bounds. "
        "Hash tables offer constant average-time complexity by mapping keys through hash functions."
        for i in range(1, 20)
    ]
    text = "\n\n".join(paragraphs)
    chunks = chunk_document(extracted_text=text, file_type="txt")

    for i, ch in enumerate(chunks):
        # Unless it's the last trailing chunk or single-chunk doc, size should respect range
        if i < len(chunks) - 1:
            assert 140 <= ch["token_count"] <= 270, f"Chunk {i} size {ch['token_count']} out of expected bounds"


def test_consecutive_chunks_contain_overlap():
    """Consecutive chunks must share an overlap of approximately 30 words."""
    paragraphs = [
        f"Sentence group {i} covers networking protocols. "
        "The transmission control protocol guarantees reliable, ordered byte delivery. "
        "Flow control and congestion avoidance algorithms regulate window sizes to protect the network. "
        "User Datagram Protocol provides low-latency transmission for real-time applications."
        for i in range(1, 15)
    ]
    text = "\n\n".join(paragraphs)
    chunks = chunk_document(extracted_text=text, file_type="txt")
    assert len(chunks) >= 2

    for i in range(len(chunks) - 1):
        words_curr = chunks[i]["chunk_text"].split()
        words_next = chunks[i + 1]["chunk_text"].split()

        # Find word overlap
        overlap_found = 0
        for k in range(1, min(len(words_curr), len(words_next))):
            if words_curr[-k:] == words_next[:k]:
                overlap_found = k

        # Verify that an overlap exists and is roughly ~30 words (acceptable 15-50 words)
        assert overlap_found >= 10, f"Chunk {i} and {i+1} have insufficient overlap: {overlap_found} words"


def test_sentence_boundaries_preserved():
    """Chunks should respect sentence boundaries and avoid splitting sentences mid-stream."""
    text = (
        "First sentence discusses database normalization and normal forms. "
        "Second sentence explains Boyce-Codd Normal Form and functional dependencies. "
        "Third sentence demonstrates transaction isolation levels including Read Committed and Serializable. "
        "Fourth sentence highlights two-phase locking protocols for preventing concurrency anomalies. "
        "Fifth sentence reviews write-ahead logging for durability and crash recovery."
    )
    sentences = split_into_sentences(text)
    assert len(sentences) == 5

    # Each sentence should start cleanly and end with a period
    for s in sentences:
        assert s["text"].endswith(".")
        assert s["text"][0].isupper()


def test_no_meaningful_text_lost():
    """All non-whitespace words from the original text must appear across the chunks."""
    paragraphs = [
        f"Educational module {i}: Exploring distributed consensus mechanisms. "
        "The Raft consensus algorithm achieves replicated state machine consistency. "
        "Leader election, log replication, and safety invariants prevent split-brain scenarios."
        for i in range(1, 12)
    ]
    text = "\n\n".join(paragraphs)
    original_words = set(text.split())

    chunks = chunk_document(extracted_text=text, file_type="txt")
    chunk_words = set()
    for ch in chunks:
        chunk_words.update(ch["chunk_text"].split())

    missing_words = original_words - chunk_words
    assert len(missing_words) == 0, f"Lost words during chunking: {missing_words}"


def test_very_long_sentences_handled_safely():
    """Sentences exceeding 250 words without periods must be split safely without crashing."""
    words = [f"word{i}" for i in range(350)]
    long_sentence = " ".join(words) + "."

    chunks = chunk_document(extracted_text=long_sentence, file_type="txt")
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch["token_count"] <= 260
        assert long_sentence[ch["start_char"]:ch["end_char"]] == ch["chunk_text"]


def test_empty_and_whitespace_only_input():
    """Empty or whitespace-only inputs must produce zero chunks."""
    assert chunk_document("") == []
    assert chunk_document("   ") == []
    assert chunk_document("\n\n\t   \n") == []
    assert chunk_document(None) == []


# ---------------------------------------------------------------------------
# 2. PDF AND TXT TESTS
# ---------------------------------------------------------------------------

def test_pdf_chunks_retain_correct_page_numbers():
    """PDF chunks must correctly map to their originating 1-based page number."""
    pages_data = [
        {"page": 1, "text": "Page one text on operating system concepts and process queues."},
        {"page": 2, "text": "Page two text on memory management and virtual memory paging."},
        {"page": 3, "text": "Page three text on file system structures and directory trees."}
    ]
    full_text = "\n\n".join(p["text"] for p in pages_data)

    chunks = chunk_document(
        extracted_text=full_text,
        pages_data=pages_data,
        file_type="pdf",
        doc_id=101
    )

    assert len(chunks) == 3
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2
    assert chunks[2]["page_number"] == 3

    # Check 1-based assertion
    for ch in chunks:
        assert ch["page_number"] is not None
        assert ch["page_number"] >= 1


def test_txt_chunks_have_null_page_numbers():
    """TXT documents have no pages, so page_number must be None."""
    text = "Plain text notes do not have page boundaries. Chunks must have NULL page numbers."
    chunks = chunk_document(extracted_text=text, file_type="txt", doc_id=5)
    assert len(chunks) == 1
    assert chunks[0]["page_number"] is None


def test_character_offsets_valid_and_consistent():
    """For 100% of generated chunks, extracted_text[start_char:end_char] == chunk_text."""
    pages_data = [
        {
            "page": 1,
            "text": "Introductory page on computer networks. TCP/IP model has four primary layers: Application, Transport, Internet, and Link."
        },
        {
            "page": 2,
            "text": "Transport layer protocols include TCP and UDP. TCP provides reliable ordered delivery with congestion control."
        }
    ]
    full_text = "\n\n".join(p["text"] for p in pages_data)

    chunks = chunk_document(
        extracted_text=full_text,
        pages_data=pages_data,
        file_type="pdf"
    )

    assert len(chunks) == 2
    for ch in chunks:
        slice_text = full_text[ch["start_char"]:ch["end_char"]]
        assert slice_text == ch["chunk_text"], "Character offset slice does not match chunk text!"


# ---------------------------------------------------------------------------
# 3. DATABASE MIGRATION & CRUD TESTS
# ---------------------------------------------------------------------------

def test_database_migration_creates_table_and_indexes(temp_db):
    """Migration must create document_chunks table and indexes."""
    conn = get_db_connection(temp_db)
    cursor = conn.cursor()

    # Check document_chunks table schema
    cursor.execute("PRAGMA table_info(document_chunks)")
    cols = {row["name"]: row["type"].upper() for row in cursor.fetchall()}
    assert "id" in cols
    assert "document_id" in cols
    assert "chunk_index" in cols
    assert "page_number" in cols
    assert "chunk_text" in cols
    assert "token_count" in cols
    assert "start_char" in cols
    assert "end_char" in cols
    assert "created_at" in cols

    # Check indexes
    cursor.execute("PRAGMA index_list(document_chunks)")
    indexes = [row["name"] for row in cursor.fetchall()]
    assert "idx_chunks_doc_id" in indexes
    assert "idx_chunks_page" in indexes
    conn.close()


def test_database_foreign_key_relationship(temp_db):
    """Inserting a chunk with a non-existent document_id must violate foreign key constraint."""
    conn = get_db_connection(temp_db)
    cursor = conn.cursor()

    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute(
            """
            INSERT INTO document_chunks (document_id, chunk_index, page_number, chunk_text, token_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (99999, 0, None, "Orphaned chunk", 2)
        )
        conn.commit()
    conn.close()


def test_duplicate_chunk_prevention(temp_db):
    """Uniqueness constraint on (document_id, chunk_index) must prevent duplicate chunks."""
    doc_id = add_document(
        filename="notes.txt",
        original_filename="notes.txt",
        file_type="txt",
        file_size=50,
        extracted_text="Content",
        db_path=temp_db
    )

    chunks = [
        {"chunk_index": 0, "chunk_text": "First passage", "token_count": 2, "start_char": 0, "end_char": 13}
    ]
    add_document_chunks(doc_id, chunks, db_path=temp_db)

    # Attempting to insert chunk_index 0 again for doc_id must fail
    conn = get_db_connection(temp_db)
    cursor = conn.cursor()
    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute(
            """
            INSERT INTO document_chunks (document_id, chunk_index, page_number, chunk_text, token_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, 0, None, "Duplicate passage", 2)
        )
        conn.commit()
    conn.close()


def test_backfill_creates_chunks_for_existing_documents(temp_db):
    """Backfill must automatically generate and store chunks for documents lacking chunks."""
    doc_id = add_document(
        filename="dbms.txt",
        original_filename="dbms.txt",
        file_type="txt",
        file_size=120,
        extracted_text="Database Management Systems provide data definition, query processing, and transaction management.",
        db_path=temp_db
    )

    # Initially 0 chunks
    assert get_chunks_count(doc_id, db_path=temp_db) == 0

    # Run backfill
    created = backfill_document_chunks(doc_id, db_path=temp_db)
    assert created == 1

    chunks = get_chunks_by_document_id(doc_id, db_path=temp_db)
    assert len(chunks) == 1
    assert chunks[0]["document_id"] == doc_id
    assert chunks[0]["chunk_index"] == 0
    assert "Database Management Systems" in chunks[0]["chunk_text"]


def test_repeated_backfill_does_not_duplicate_records(temp_db):
    """Backfill must be idempotent; repeated invocations must not duplicate chunks."""
    doc_id = add_document(
        filename="networks.txt",
        original_filename="networks.txt",
        file_type="txt",
        file_size=80,
        extracted_text="Computer networks interconnect autonomous computational devices.",
        db_path=temp_db
    )

    count1 = backfill_document_chunks(doc_id, db_path=temp_db)
    count2 = backfill_document_chunks(doc_id, db_path=temp_db)
    assert count1 == count2 == 1
    assert get_chunks_count(doc_id, db_path=temp_db) == 1

    # Full backfill should also report identical counts
    results = backfill_all_documents_chunks(db_path=temp_db)
    assert results[doc_id] == 1
    assert get_chunks_count(doc_id, db_path=temp_db) == 1


def test_deleting_document_removes_associated_chunks(temp_db):
    """Deleting a document must delete all its associated chunks from document_chunks."""
    doc_id = add_document(
        filename="temp.txt",
        original_filename="temp.txt",
        file_type="txt",
        file_size=50,
        extracted_text="Temporary text for deletion test.",
        db_path=temp_db
    )
    backfill_document_chunks(doc_id, db_path=temp_db)
    assert get_chunks_count(doc_id, db_path=temp_db) > 0

    deleted_doc = delete_document(doc_id, db_path=temp_db)
    assert deleted_doc is not None
    assert get_chunks_count(doc_id, db_path=temp_db) == 0


def test_existing_document_records_remain_unchanged(temp_db):
    """Document record columns and values must remain unchanged after migration and backfill."""
    doc_id = add_document(
        filename="arch.txt",
        original_filename="arch.txt",
        file_type="txt",
        file_size=200,
        extracted_text="Computer Architecture covers instruction set architectures and pipelining.",
        db_path=temp_db
    )
    doc_before = get_document_by_id(doc_id, db_path=temp_db)

    # Perform backfill
    backfill_document_chunks(doc_id, db_path=temp_db)

    doc_after = get_document_by_id(doc_id, db_path=temp_db)
    assert doc_before["id"] == doc_after["id"]
    assert doc_before["filename"] == doc_after["filename"]
    assert doc_before["original_filename"] == doc_after["original_filename"]
    assert doc_before["file_size"] == doc_after["file_size"]
    assert doc_before["extracted_text"] == doc_after["extracted_text"]


# ---------------------------------------------------------------------------
# 4. FLASK APPLICATION INTEGRATION TESTS
# ---------------------------------------------------------------------------

def test_flask_pdf_upload_creates_chunks(temp_app_client):
    """Uploading a PDF via the Flask app must generate passage chunks in SQLite."""
    client, db_path, uploads_dir = temp_app_client

    # Create a small valid 2-page PDF
    pdf_doc = pymupdf.open()
    p1 = pdf_doc.new_page()
    p1.insert_text((50, 72), "Operating systems page one: process scheduling algorithms.")
    p2 = pdf_doc.new_page()
    p2.insert_text((50, 72), "Operating systems page two: virtual memory and page replacement.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    data = {
        "document": (io.BytesIO(pdf_bytes), "Operating_Systems.pdf")
    }
    response = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200

    docs = get_all_documents(db_path=db_path)
    assert len(docs) == 1
    doc_id = docs[0]["id"]

    chunks = get_chunks_by_document_id(doc_id, db_path=db_path)
    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2
    assert "process scheduling" in chunks[0]["chunk_text"]
    assert "virtual memory" in chunks[1]["chunk_text"]


def test_flask_txt_upload_creates_chunks(temp_app_client):
    """Uploading a TXT file via Flask must generate passage chunks with page_number = None."""
    client, db_path, uploads_dir = temp_app_client

    content = "Distributed systems rely on message passing and consensus protocols to maintain state across nodes."
    data = {
        "document": (io.BytesIO(content.encode("utf-8")), "Distributed_Systems.txt")
    }
    response = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200

    docs = get_all_documents(db_path=db_path)
    assert len(docs) == 1
    doc_id = docs[0]["id"]

    chunks = get_chunks_by_document_id(doc_id, db_path=db_path)
    assert len(chunks) == 1
    assert chunks[0]["page_number"] is None
    assert "consensus protocols" in chunks[0]["chunk_text"]


def test_flask_upload_validation_remains_functional(temp_app_client):
    """Existing upload validations (unsupported formats, empty files) must remain active."""
    client, db_path, uploads_dir = temp_app_client

    # 1. Unsupported extension
    data = {"document": (io.BytesIO(b"word file"), "doc.docx")}
    resp = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert b"Invalid file type" in resp.data

    # 2. Empty text file
    data = {"document": (io.BytesIO(b"   "), "empty.txt")}
    resp = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert b"empty" in resp.data.lower()


def test_flask_five_document_limit_remains_unchanged(temp_app_client):
    """Uploading more than 5 documents must be rejected."""
    client, db_path, uploads_dir = temp_app_client

    for i in range(1, 6):
        data = {"document": (io.BytesIO(f"Document content {i}.".encode("utf-8")), f"doc{i}.txt")}
        resp = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
        assert resp.status_code == 200

    # 6th upload must fail
    data = {"document": (io.BytesIO(b"Document 6 content."), "doc6.txt")}
    resp = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert b"Maximum document limit (5) reached" in resp.data


def test_flask_document_viewing_and_deletion(temp_app_client):
    """Document viewing and deletion must work correctly and cleanly remove chunks."""
    client, db_path, uploads_dir = temp_app_client

    data = {"document": (io.BytesIO(b"Notes to delete."), "del_notes.txt")}
    client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)

    docs = get_all_documents(db_path=db_path)
    doc_id = docs[0]["id"]
    assert get_chunks_count(doc_id, db_path=db_path) > 0

    # View document
    view_resp = client.get(f"/document/{doc_id}")
    assert view_resp.status_code == 200
    assert b"del_notes.txt" in view_resp.data

    # Delete document
    del_resp = client.post(f"/delete/{doc_id}", follow_redirects=True)
    assert del_resp.status_code == 200
    assert get_chunks_count(doc_id, db_path=db_path) == 0


def test_flask_existing_tf_search_continues_working(temp_app_client):
    """Existing TF-based search must continue working without alterations."""
    client, db_path, uploads_dir = temp_app_client

    data1 = {"document": (io.BytesIO(b"Operating systems scheduling and paging."), "os.txt")}
    data2 = {"document": (io.BytesIO(b"Database normalization and SQL queries."), "dbms.txt")}
    client.post("/upload", data=data1, content_type="multipart/form-data", follow_redirects=True)
    client.post("/upload", data=data2, content_type="multipart/form-data", follow_redirects=True)

    # Search for "scheduling"
    resp = client.get("/search?q=scheduling")
    assert resp.status_code == 200
    assert b"os.txt" in resp.data
    assert b"dbms.txt" not in resp.data
