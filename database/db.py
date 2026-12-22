"""
Database Module for Smart Document Search and Information Retrieval System.
Provides functions to interact with the SQLite database storing uploaded documents
and sentence-aware passage chunks with 1-based PDF page numbers.
"""

import os
import sqlite3
import json
from typing import Optional, List, Dict, Any, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "documents.db")


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Establish and return a connection to the SQLite database.
    Configures row_factory to sqlite3.Row for dict-like column access.
    Enables foreign keys.
    """
    path = db_path if db_path is not None else DEFAULT_DB_PATH

    if path != ":memory:":
        parent_dir = os.path.dirname(path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initialize the database by creating 'documents' and 'document_chunks' tables and indexes if they do not exist.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            extracted_text TEXT NOT NULL,
            pages_json TEXT DEFAULT '',
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            page_number INTEGER,
            chunk_text TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            start_char INTEGER,
            end_char INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
            UNIQUE(document_id, chunk_index)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks(document_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_page ON document_chunks(page_number);")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chunk_embeddings (
            chunk_id INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            model_name TEXT NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (chunk_id) REFERENCES document_chunks(id) ON DELETE CASCADE
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model ON document_chunk_embeddings(model_name);")
    conn.commit()
    conn.close()


def add_document(
    filename: str,
    original_filename: str,
    file_type: str,
    file_size: int,
    extracted_text: str,
    pages_json: str = "",
    db_path: Optional[str] = None
) -> int:
    """
    Insert a newly uploaded document record into SQLite.
    Returns the newly created document's ID.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO documents (filename, original_filename, file_type, file_size, extracted_text, pages_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (filename, original_filename, file_type, file_size, extracted_text, pages_json)
    )
    doc_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return doc_id


def get_document_by_id(doc_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single document by its ID.
    Parses pages_json into a list of page dicts if present.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    doc = dict(row)
    if doc.get("pages_json"):
        try:
            doc["pages"] = json.loads(doc["pages_json"])
        except Exception:
            doc["pages"] = []
    else:
        doc["pages"] = []

    return doc


def get_all_documents(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all documents from the database, ordered by upload date descending.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    result = []
    for row in rows:
        d = dict(row)
        if d.get("pages_json"):
            try:
                d["pages"] = json.loads(d["pages_json"])
            except Exception:
                d["pages"] = []
        else:
            d["pages"] = []
        result.append(d)
    return result


def get_documents_count(db_path: Optional[str] = None) -> int:
    """
    Return the total number of documents in the database.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM documents")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def delete_document(doc_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Delete a document by its ID.
    Also ensures all associated passage chunks are removed.
    Returns the document dictionary before deletion if found, else None.
    """
    doc = get_document_by_id(doc_id, db_path)
    if not doc:
        return None

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()
    return doc


def add_document_chunks(
    doc_id: int,
    chunks: List[Dict[str, Any]],
    db_path: Optional[str] = None
) -> int:
    """
    Insert a list of passage chunks for a document into document_chunks.
    Returns the number of chunks successfully inserted.
    """
    if not chunks:
        return 0

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    inserted = 0
    for chunk in chunks:
        cursor.execute(
            """
            INSERT INTO document_chunks (
                document_id, chunk_index, page_number, chunk_text,
                token_count, start_char, end_char
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                chunk["chunk_index"],
                chunk.get("page_number"),
                chunk["chunk_text"],
                chunk["token_count"],
                chunk.get("start_char"),
                chunk.get("end_char")
            )
        )
        inserted += 1
    conn.commit()
    conn.close()
    return inserted


def get_chunks_by_document_id(doc_id: int, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all passage chunks for a given document ordered by chunk_index ascending.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, document_id, chunk_index, page_number, chunk_text,
               token_count, start_char, end_char, created_at
        FROM document_chunks
        WHERE document_id = ?
        ORDER BY chunk_index ASC
        """,
        (doc_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_chunk_by_id(chunk_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single passage chunk by its primary key ID.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, document_id, chunk_index, page_number, chunk_text,
               token_count, start_char, end_char, created_at
        FROM document_chunks
        WHERE id = ?
        """,
        (chunk_id,)
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_chunks(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all chunks across all documents, ordered by document_id and chunk_index.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, document_id, chunk_index, page_number, chunk_text,
               token_count, start_char, end_char, created_at
        FROM document_chunks
        ORDER BY document_id ASC, chunk_index ASC
        """
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_chunks_with_documents(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all passage chunks joined with parent document metadata for Inverted Indexing.
    Returns list of dicts with:
      chunk_id, document_id, chunk_index, page_number, chunk_text, token_count,
      start_char, end_char, filename, original_filename, file_type, file_size, upload_date.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT c.id as chunk_id, c.document_id, c.chunk_index, c.page_number,
               c.chunk_text, c.token_count, c.start_char, c.end_char, c.created_at,
               d.filename, d.original_filename, d.file_type, d.file_size, d.upload_date
        FROM document_chunks c
        JOIN documents d ON c.document_id = d.id
        ORDER BY c.document_id ASC, c.chunk_index ASC
        """
    )
    rows = cursor.fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["id"] = d["chunk_id"]
        result.append(d)
    return result


def get_chunks_count(doc_id: Optional[int] = None, db_path: Optional[str] = None) -> int:
    """
    Return total chunk count (or count for a specific document_id if provided).
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if doc_id is not None:
        cursor.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id = ?", (doc_id,))
    else:
        cursor.execute("SELECT COUNT(*) FROM document_chunks")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def delete_chunks_by_document_id(doc_id: int, db_path: Optional[str] = None) -> int:
    """
    Delete all chunks associated with a document_id.
    Returns the number of deleted rows.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def backfill_document_chunks(doc_id: int, db_path: Optional[str] = None) -> int:
    """
    Idempotently generate and insert passage chunks for a single document.
    If the document already has chunks in document_chunks, skips generation and returns existing count.
    """
    existing_count = get_chunks_count(doc_id, db_path=db_path)
    if existing_count > 0:
        return existing_count

    doc = get_document_by_id(doc_id, db_path=db_path)
    if not doc:
        return 0

    from search.chunking import chunk_document

    extracted_text = doc.get("extracted_text", "")
    pages_data = doc.get("pages", [])
    file_type = doc.get("file_type", "txt")

    chunks = chunk_document(
        extracted_text=extracted_text,
        pages_data=pages_data,
        file_type=file_type,
        doc_id=doc_id
    )

    if chunks:
        return add_document_chunks(doc_id, chunks, db_path=db_path)
    return 0


def backfill_all_documents_chunks(db_path: Optional[str] = None) -> Dict[int, int]:
    """
    Idempotently backfill chunks for all documents in the database that do not yet have chunks.
    Returns a dict mapping doc_id -> chunks_created_or_existing.
    """
    docs = get_all_documents(db_path=db_path)
    results: Dict[int, int] = {}
    for doc in docs:
        d_id = doc["id"]
        count = backfill_document_chunks(d_id, db_path=db_path)
        results[d_id] = count
    return results


def format_file_size(size_bytes: int) -> str:
    """
    Format byte count into human-readable string (e.g. 15.2 KB, 2.1 MB).
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


# Backward compatibility aliases
def add_note(title: str, content: str, category: str = "General", db_path: Optional[str] = None) -> int:
    doc_id = add_document(
        filename=f"note_{title.lower().replace(' ', '_')}.txt",
        original_filename=f"{title}.txt",
        file_type="txt",
        file_size=len(content.encode('utf-8')),
        extracted_text=content,
        db_path=db_path
    )
    from search.chunking import chunk_document
    chunks = chunk_document(extracted_text=content, file_type="txt", doc_id=doc_id)
    if chunks:
        add_document_chunks(doc_id, chunks, db_path=db_path)
    return doc_id


get_note_by_id = get_document_by_id
get_all_notes = get_all_documents
get_notes_count = get_documents_count
delete_note = delete_document
get_categories = lambda db_path=None: ["PDF", "TXT"]


def update_note(note_id: int, title: str, content: str, category: str = "General", db_path: Optional[str] = None) -> bool:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE documents SET original_filename = ?, extracted_text = ? WHERE id = ?",
        (f"{title}.txt", content, note_id)
    )
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    if updated:
        delete_chunks_by_document_id(note_id, db_path=db_path)
        from search.chunking import chunk_document
        chunks = chunk_document(extracted_text=content, file_type="txt", doc_id=note_id)
        if chunks:
            add_document_chunks(note_id, chunks, db_path=db_path)
    return updated


# Backward compatibility for legacy tests checking embeddings tables
def add_chunk_embedding(
    chunk_id: int,
    embedding_blob: bytes,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    embedding_dim: int = 384,
    db_path: Optional[str] = None
) -> None:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT OR REPLACE INTO document_chunk_embeddings (chunk_id, embedding, model_name, embedding_dimension)
        VALUES (?, ?, ?, ?)
        """,
        (chunk_id, embedding_blob, model_name, embedding_dim)
    )
    conn.commit()
    conn.close()


def add_chunk_embeddings_batch(
    records: List[Tuple[int, bytes, str, int]],
    db_path: Optional[str] = None
) -> int:
    if not records:
        return 0
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT OR REPLACE INTO document_chunk_embeddings (chunk_id, embedding, model_name, embedding_dimension)
        VALUES (?, ?, ?, ?)
        """,
        records
    )
    inserted = cursor.rowcount
    conn.commit()
    conn.close()
    return inserted


def get_chunk_embedding(chunk_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT chunk_id, embedding, model_name, embedding_dimension, created_at FROM document_chunk_embeddings WHERE chunk_id = ?",
        (chunk_id,)
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_chunk_embeddings(model_name: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if model_name:
        cursor.execute("SELECT chunk_id, embedding, model_name, embedding_dimension, created_at FROM document_chunk_embeddings WHERE model_name = ? ORDER BY chunk_id ASC", (model_name,))
    else:
        cursor.execute("SELECT chunk_id, embedding, model_name, embedding_dimension, created_at FROM document_chunk_embeddings ORDER BY chunk_id ASC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_chunks_with_embeddings(model_name: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if model_name:
        cursor.execute(
            """
            SELECT c.id as chunk_id, c.document_id, c.chunk_index, c.page_number,
                   c.chunk_text, c.token_count, c.start_char, c.end_char, c.created_at,
                   d.filename, d.original_filename, d.file_type, d.file_size, d.upload_date,
                   e.embedding, e.model_name, e.embedding_dimension
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN document_chunk_embeddings e ON c.id = e.chunk_id
            WHERE e.model_name = ?
            ORDER BY c.document_id ASC, c.chunk_index ASC
            """,
            (model_name,)
        )
    else:
        cursor.execute(
            """
            SELECT c.id as chunk_id, c.document_id, c.chunk_index, c.page_number,
                   c.chunk_text, c.token_count, c.start_char, c.end_char, c.created_at,
                   d.filename, d.original_filename, d.file_type, d.file_size, d.upload_date,
                   e.embedding, e.model_name, e.embedding_dimension
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            JOIN document_chunk_embeddings e ON c.id = e.chunk_id
            ORDER BY c.document_id ASC, c.chunk_index ASC
            """
        )
    rows = cursor.fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["id"] = d["chunk_id"]
        result.append(d)
    return result


def get_chunks_without_embeddings(model_name: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if model_name:
        cursor.execute(
            """
            SELECT c.id as chunk_id, c.document_id, c.chunk_index, c.page_number,
                   c.chunk_text, c.token_count, c.start_char, c.end_char, c.created_at,
                   d.filename, d.original_filename, d.file_type, d.file_size, d.upload_date
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            LEFT JOIN document_chunk_embeddings e ON c.id = e.chunk_id AND e.model_name = ?
            WHERE e.chunk_id IS NULL
            ORDER BY c.document_id ASC, c.chunk_index ASC
            """,
            (model_name,)
        )
    else:
        cursor.execute(
            """
            SELECT c.id as chunk_id, c.document_id, c.chunk_index, c.page_number,
                   c.chunk_text, c.token_count, c.start_char, c.end_char, c.created_at,
                   d.filename, d.original_filename, d.file_type, d.file_size, d.upload_date
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            LEFT JOIN document_chunk_embeddings e ON c.id = e.chunk_id
            WHERE e.chunk_id IS NULL
            ORDER BY c.document_id ASC, c.chunk_index ASC
            """
        )
    rows = cursor.fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["id"] = d["chunk_id"]
        result.append(d)
    return result


def get_embeddings_count(model_name: Optional[str] = None, db_path: Optional[str] = None) -> int:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if model_name:
        cursor.execute("SELECT COUNT(*) FROM document_chunk_embeddings WHERE model_name = ?", (model_name,))
    else:
        cursor.execute("SELECT COUNT(*) FROM document_chunk_embeddings")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def delete_chunk_embeddings_by_doc_id(doc_id: int, db_path: Optional[str] = None) -> int:
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM document_chunk_embeddings WHERE chunk_id IN (SELECT id FROM document_chunks WHERE document_id = ?)",
        (doc_id,)
    )
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted
