"""
Flask Application for Smart Notes Search & Information Retrieval System.
Provides web interface and RESTful routes for document upload (PDF/TXT),
local text extraction, passage segmentation, Inverted Index construction,
TF-IDF Cosine Similarity ranking, and secure inline PDF streaming (#page=N).
"""

import os
import secrets
import uuid
import json
from werkzeug.utils import secure_filename
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    abort,
    send_from_directory
)
from database.db import (
    init_db,
    add_document,
    get_document_by_id,
    get_all_documents,
    get_documents_count,
    delete_document,
    format_file_size,
    add_document_chunks,
    backfill_all_documents_chunks,
    DEFAULT_DB_PATH
)
from search.extractor import extract_document_text, DocumentExtractionError
from search.chunking import chunk_document
from search.indexing import InvertedIndex
from search.retrieval import search_tfidf, search_documents
from seed_documents import seed_sample_documents

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
# 10 MB Maximum upload size limit
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MAX_DOCUMENTS = 5
ALLOWED_EXTENSIONS = {"pdf", "txt"}

# Global in-memory Inverted Index (Passage-level TF-IDF retrieval)
inverted_index = InvertedIndex()
# Aliases for legacy test harness compatibility
bm25_index = inverted_index
semantic_index = inverted_index


def allowed_file(filename: str) -> bool:
    """Validate that filename has an allowed extension (.pdf or .txt)."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def safe_remove_file(file_path: str) -> None:
    """Safely delete a file from disk, tolerating Windows file-locking race conditions."""
    if not file_path or not os.path.exists(file_path):
        return
    try:
        os.remove(file_path)
    except Exception:
        import gc
        gc.collect()
        try:
            os.remove(file_path)
        except Exception:
            pass


def initialize_app_and_index():
    """Ensure database and chunks tables exist, backfill chunks, and populate the inverted index."""
    init_db()
    backfill_all_documents_chunks()
    inverted_index.build_from_database()


# Initialize on startup
initialize_app_and_index()


@app.template_filter("format_bytes")
def format_bytes_filter(size_bytes: int) -> str:
    """Jinja filter to format byte sizes."""
    return format_file_size(size_bytes)


@app.route("/")
def index():
    """
    Dashboard route.
    Displays:
    - Search bar
    - Total uploaded documents count (out of max 5)
    - Document upload form
    - List of uploaded documents
    """
    documents = get_all_documents()
    total_count = len(documents)
    vocab_count = inverted_index.total_terms()

    return render_template(
        "index.html",
        documents=documents,
        total_count=total_count,
        max_docs=MAX_DOCUMENTS,
        vocab_count=vocab_count
    )


@app.route("/upload", methods=["POST"])
def upload_document():
    """
    Handle document upload:
    - Check maximum 5 documents limit
    - Validate file presence and extension (.pdf or .txt)
    - Save file locally with secure filename
    - Extract text page-by-page (PDF) or full text (TXT)
    - Reject empty PDFs / scanned PDFs without OCR
    - Segment into sentence-aware passages
    - Save to SQLite and update inverted index
    """
    current_count = get_documents_count()
    if current_count >= MAX_DOCUMENTS:
        flash(
            f"Maximum document limit ({MAX_DOCUMENTS}) reached. "
            "Please delete an existing document before uploading a new one.",
            "error"
        )
        return redirect(url_for("index"))

    if "document" not in request.files:
        flash("No file part provided in the upload request.", "error")
        return redirect(url_for("index"))

    file = request.files["document"]
    if not file or not file.filename:
        flash("No file selected. Please choose a PDF or TXT document to upload.", "error")
        return redirect(url_for("index"))

    original_filename = file.filename.strip()
    if not allowed_file(original_filename):
        flash(
            f"Invalid file type '{original_filename}'. Only PDF (.pdf) and plain text (.txt) documents are accepted.",
            "error"
        )
        return redirect(url_for("index"))

    ext = original_filename.rsplit(".", 1)[1].lower()
    safe_base = secure_filename(original_filename)
    if not safe_base:
        safe_base = f"document.{ext}"

    # Generate a unique stored filename to prevent collisions
    unique_stored_filename = f"{uuid.uuid4().hex[:8]}_{safe_base}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_stored_filename)

    try:
        file.save(save_path)
    except Exception as e:
        flash(f"Failed to save uploaded file: {str(e)}", "error")
        return redirect(url_for("index"))

    file_size = os.path.getsize(save_path)

    # Extract text from document
    try:
        extracted_text, pages_data = extract_document_text(save_path, ext)
    except DocumentExtractionError as err:
        safe_remove_file(save_path)
        flash(str(err), "error")
        return redirect(url_for("index"))
    except Exception as err:
        safe_remove_file(save_path)
        flash(f"Unexpected error extracting text: {str(err)}", "error")
        return redirect(url_for("index"))

    pages_json = json.dumps(pages_data) if pages_data else ""

    # Generate passage chunks before database write
    try:
        chunks = chunk_document(
            extracted_text=extracted_text,
            pages_data=pages_data,
            file_type=ext
        )
    except Exception as err:
        safe_remove_file(save_path)
        flash(f"Error generating passage chunks: {str(err)}", "error")
        return redirect(url_for("index"))

    # Insert into SQLite database
    new_doc_id = add_document(
        filename=unique_stored_filename,
        original_filename=original_filename,
        file_type=ext,
        file_size=file_size,
        extracted_text=extracted_text,
        pages_json=pages_json
    )

    # Store chunks safely with document ID association
    if chunks:
        for c in chunks:
            c["document_id"] = new_doc_id
        try:
            add_document_chunks(new_doc_id, chunks)
        except Exception as err:
            delete_document(new_doc_id)
            safe_remove_file(save_path)
            flash(f"Error storing document chunks in database: {str(err)}", "error")
            return redirect(url_for("index"))

    # Update inverted index from database
    inverted_index.build_from_database()

    flash(f"Document '{original_filename}' uploaded and indexed successfully!", "success")
    return redirect(url_for("index"))


@app.route("/document/<int:id>")
def document_detail(id: int):
    """
    View details and extracted text of an uploaded document.
    """
    doc = get_document_by_id(id)
    if not doc:
        abort(404, description=f"Document with ID {id} was not found.")

    return render_template("document_detail.html", doc=doc)


@app.route("/view-pdf/<int:id>")
def view_pdf(id: int):
    """
    Safely stream the original uploaded PDF file for inline browser viewing.
    Supports #page=N browser fragment navigation without exposing server paths.
    Hardened against path traversal, sibling-directory prefix confusion,
    directory requests, and invalid stored filenames.
    """
    doc = get_document_by_id(id)
    if not doc:
        abort(404, description=f"Document with ID {id} was not found.")

    if doc.get("file_type", "").lower() != "pdf":
        flash("PDF viewer is only available for PDF documents.", "error")
        return redirect(url_for("document_detail", id=id))

    raw_filename = doc.get("filename")
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        abort(404, description="Invalid document filename.")

    # Explicitly reject invalid or unexpected stored filenames
    if (
        "/" in raw_filename
        or "\\" in raw_filename
        or ".." in raw_filename
        or "\x00" in raw_filename
        or raw_filename != os.path.basename(raw_filename)
    ):
        abort(404, description="Invalid document filename.")

    upload_folder_real = os.path.realpath(app.config["UPLOAD_FOLDER"])
    file_path_real = os.path.realpath(os.path.join(upload_folder_real, raw_filename))

    # Robust canonical path containment verification using os.path.commonpath
    try:
        common = os.path.commonpath([upload_folder_real, file_path_real])
        is_contained = (
            os.path.normcase(common) == os.path.normcase(upload_folder_real)
            and os.path.normcase(file_path_real) != os.path.normcase(upload_folder_real)
        )
    except (ValueError, OSError):
        is_contained = False

    if not is_contained:
        abort(404, description="PDF file not found.")

    # Reject missing files, non-regular files, and directories safely
    if not os.path.isfile(file_path_real):
        abort(404, description="Original PDF file not found.")

    safe_download_name = os.path.basename(doc.get("original_filename") or raw_filename)

    return send_from_directory(
        upload_folder_real,
        raw_filename,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=safe_download_name
    )


@app.route("/delete/<int:id>", methods=["POST"])
def delete_document_route(id: int):
    """
    Delete a document:
    1. Remove database record and associated chunks
    2. Remove physical uploaded file
    3. Rebuild inverted index
    """
    doc = delete_document(id)
    if not doc:
        abort(404, description=f"Document with ID {id} was not found.")

    filename = doc["filename"]
    original_name = doc.get("original_filename", filename)

    # Delete physical file
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    safe_remove_file(file_path)

    # Rebuild inverted index after deletion
    inverted_index.build_from_database()

    flash(f"Document '{original_name}' has been deleted.", "success")
    return redirect(url_for("index"))


@app.route("/search")
def search():
    """
    Search route:
    Executes TF-IDF Cosine Similarity Information Retrieval across passage chunks.
    Supports top_k limit (5, 10, 20) and file_type filtering (pdf, txt).
    """
    query = request.args.get("q", "")
    top_k = request.args.get("top_k", 10, type=int)
    if top_k not in [5, 10, 20]:
        top_k = 10
    file_type_filter = request.args.get("file_type", "").lower().strip()
    all_docs = get_all_documents()

    # If inverted index is empty but documents exist in DB, populate it
    if inverted_index.total_passages() == 0 and len(all_docs) > 0:
        inverted_index.build_from_database()

    search_data = search_tfidf(
        query=query,
        index=inverted_index,
        top_k=top_k,
        file_type_filter=file_type_filter
    )

    return render_template(
        "search_results.html",
        query=search_data["query"],
        query_tokens=search_data["query_tokens"],
        results=search_data["results"],
        total_results=search_data["total_results"],
        message=search_data["message"],
        total_docs_in_db=len(all_docs),
        method="TF-IDF",
        top_k=top_k,
        file_type_filter=file_type_filter
    )


@app.route("/load-samples", methods=["POST"])
def load_samples():
    """
    Generate and index sample educational PDF and TXT documents.
    """
    added_count = seed_sample_documents()
    inverted_index.build_from_database()
    flash(f"Successfully loaded and indexed {added_count} sample educational documents!", "success")
    return redirect(url_for("index"))


@app.errorhandler(413)
def file_too_large(e):
    """Handle uploads exceeding 10 MB limit."""
    flash("File is too large! Maximum allowed upload size is 10 MB.", "error")
    return redirect(url_for("index"))


@app.errorhandler(404)
def page_not_found(e):
    """Clean 404 handler."""
    error_msg = getattr(e, "description", "The requested document or page was not found.")
    return render_template("404.html", error_message=error_msg), 404


if __name__ == "__main__":
    print("Starting Smart Notes Search System on http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=False)
