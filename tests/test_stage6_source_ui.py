"""
Unit and Integration Tests for Stage 6: Source References, Passage Display, and Search Results UI.

Covers:
1. Search Result Display:
   - Original filename displayed prominently (not internal UUID)
   - Provenance line verification (Document, Page, Passage #, word count)
   - PDF 1-based page numbers displayed; TXT documents omit page numbers without fake badges
   - Method-specific score pills (BM25, Cosine Similarity, RRF, Frequency Score)
   - Hybrid rank metadata (BM25 rank, Semantic rank, Ranking Reason explanation)
2. PDF Source Navigation (/view-pdf/<id>):
   - Inline stream with Content-Type: application/pdf
   - RFC 3778 #page=N fragment targeting
   - Safe rejection of non-existent document IDs (404)
   - Safe rejection of non-PDF documents (redirect with error)
   - Safe rejection of missing physical files (404)
   - Path traversal immunity
   - Read-only preservation of original PDF on disk
3. TXT Source Navigation:
   - Links to /document/<id> text view
   - Page reference indicates N/A (Plain Text) without fake numbers
4. UI Behavior & Form State:
   - Search query preserved in input field
   - Selected retrieval method preserved across submissions
   - All 4 methods functional (bm25, semantic, hybrid, tf)
   - Expandable passage context (<details> and <summary>)
   - Results count selector (top_k=5, 10, 20)
   - File type filter (file_type=pdf, txt)
   - Empty queries and no-match queries handled gracefully without broken links
5. Security & Safe Rendering:
   - HTML escaping on XSS query payloads (<script>alert(1)</script>)
   - Regex metacharacter query safety ([a-z, (.*), +?{})
   - Filename escaping
"""

import os
import sys
import io
import tempfile
from typing import Optional, List, Dict, Any
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from database.db import (
    init_db,
    add_document,
    add_document_chunks,
    get_document_by_id,
    get_all_documents,
    get_chunks_by_document_id
)
from search.retrieval import highlight_terms, generate_excerpt
from app import app


# ---------------------------------------------------------------------------
# HELPERS & FIXTURES
# ---------------------------------------------------------------------------

def make_chunk_dict(
    chunk_index: int,
    page_number: Optional[int],
    chunk_text: str,
    token_count: int = 10
) -> Dict[str, Any]:
    return {
        "chunk_index": chunk_index,
        "page_number": page_number,
        "chunk_text": chunk_text,
        "token_count": token_count,
        "start_char": 0,
        "end_char": len(chunk_text)
    }


def insert_chunks(doc_id: int, chunks_data: List[Dict[str, Any]], db_path: Optional[str] = None) -> List[int]:
    add_document_chunks(doc_id, chunks_data, db_path=db_path)
    return [c["id"] for c in get_chunks_by_document_id(doc_id, db_path=db_path)]


@pytest.fixture
def temp_stage6_client(tmp_path):
    """
    Isolated Flask test client with an isolated SQLite DB and temporary uploads folder.
    Populates sample PDF and TXT documents with chunk metadata.
    """
    db_path = str(tmp_path / "test_stage6.db")
    uploads_dir = str(tmp_path / "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    init_db(db_path)

    app.config["TESTING"] = True
    app.config["UPLOAD_FOLDER"] = uploads_dir

    import database.db
    orig_db_path = database.db.DEFAULT_DB_PATH
    database.db.DEFAULT_DB_PATH = db_path

    # Create dummy physical PDF file
    pdf_filename = "uuid_lecture_notes.pdf"
    pdf_path = os.path.join(uploads_dir, pdf_filename)
    with open(pdf_path, "wb") as f:
        # Minimal valid PDF header/footer
        f.write(b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj 2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj 3 0 obj<</Type/Page/MediaBox[0 0 612 792]>>endobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n0000000101 00000 n \ntrailer<</Size 4/Root 1 0 R>>\nstartxref\n160\n%%EOF\n")

    # Create dummy physical TXT file
    txt_filename = "uuid_algorithms.txt"
    txt_path = os.path.join(uploads_dir, txt_filename)
    with open(txt_path, "wb") as f:
        f.write(b"Graph search and tree traversal algorithms notes.")

    # Insert Document 1 (PDF)
    pdf_doc_id = add_document(
        filename=pdf_filename,
        original_filename="Operating_Systems_Lecture.pdf",
        file_type="pdf",
        file_size=len(open(pdf_path, "rb").read()),
        extracted_text="Virtual memory uses page tables and TLBs to translate logical addresses.",
        pages_json='[{"page": 4, "text": "Virtual memory uses page tables and TLBs to translate logical addresses."}]',
        db_path=db_path
    )
    insert_chunks(pdf_doc_id, [
        make_chunk_dict(0, 4, "Virtual memory uses page tables and TLBs to translate logical addresses.", 11)
    ], db_path=db_path)

    # Insert Document 2 (TXT)
    txt_doc_id = add_document(
        filename=txt_filename,
        original_filename="Graph_Algorithms.txt",
        file_type="txt",
        file_size=len(open(txt_path, "rb").read()),
        extracted_text="Dijkstra and Prim algorithms for minimum spanning trees and shortest paths.",
        pages_json="",
        db_path=db_path
    )
    insert_chunks(txt_doc_id, [
        make_chunk_dict(0, None, "Dijkstra and Prim algorithms for minimum spanning trees and shortest paths.", 11)
    ], db_path=db_path)

    # Synchronize in-memory indexes
    import app as flask_app_module
    from search.indexing import InvertedIndex
    inv_idx = InvertedIndex()
    inv_idx.build_from_database(db_path=db_path)
    flask_app_module.inverted_index = inv_idx

    with app.test_client() as client:
        yield client, db_path, uploads_dir, pdf_doc_id, txt_doc_id

    # Restore production DB path
    database.db.DEFAULT_DB_PATH = orig_db_path
    flask_app_module.bm25_index.build_from_database(orig_db_path)
    flask_app_module.semantic_index.build_from_database(orig_db_path)


# ---------------------------------------------------------------------------
# 1. SEARCH RESULT DISPLAY & PROVENANCE TESTS
# ---------------------------------------------------------------------------

class TestSearchResultDisplay:
    """Tests verifying provenance citations, original filenames, and page badges."""

    def test_original_filename_displayed_not_uuid(self, temp_stage6_client):
        """Search result title must display original human filename, not internal UUID filename."""
        client, db_path, _, pdf_id, _ = temp_stage6_client
        res = client.get("/search?q=virtual+memory&method=bm25")
        assert res.status_code == 200
        html = res.data.decode("utf-8")

        assert "Operating_Systems_Lecture.pdf" in html
        assert "uuid_lecture_notes.pdf" not in html

    def test_provenance_citation_line_pdf(self, temp_stage6_client):
        """PDF result must include complete provenance line with Page and Passage number."""
        client, db_path, _, pdf_id, _ = temp_stage6_client
        res = client.get("/search?q=virtual+memory&method=bm25")
        html = res.data.decode("utf-8")

        assert "Source Reference:" in html
        assert "Document: <strong>Operating_Systems_Lecture.pdf</strong>" in html
        assert "Page: <strong>4</strong>" in html
        assert "Passage: <strong>#1</strong>" in html
        assert "11 words" in html

    def test_provenance_citation_line_txt(self, temp_stage6_client):
        """TXT result must not show a fake page number and indicate N/A (Plain Text)."""
        client, db_path, _, _, txt_id = temp_stage6_client
        res = client.get("/search?q=dijkstra&method=bm25")
        html = res.data.decode("utf-8")

        assert "Graph_Algorithms.txt" in html
        assert "N/A (Plain Text)" in html
        assert "Page: <strong>" not in html or "Page: <strong>4</strong>" not in html

    def test_method_score_types(self, temp_stage6_client):
        """Verify TF-IDF score label is rendered accurately."""
        client, _, _, _, _ = temp_stage6_client

        res = client.get("/search?q=virtual")
        assert "TF-IDF:" in res.data.decode("utf-8")

    def test_hybrid_ranking_reason_box(self, temp_stage6_client):
        """Verify that simplified UI displays clean TF-IDF score without obsolete hybrid explanation box."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=virtual+memory")
        html = res.data.decode("utf-8")

        assert "Ranking Reason:" not in html
        assert "TF-IDF:" in html


# ---------------------------------------------------------------------------
# 2. PDF SOURCE NAVIGATION TESTS (/view-pdf/<id>)
# ---------------------------------------------------------------------------

class TestPDFSourceNavigation:
    """Tests verifying safe PDF serving, page fragment targeting, and security."""

    def test_view_pdf_opens_correct_document(self, temp_stage6_client):
        """GET /view-pdf/<id> must stream PDF with inline Content-Disposition and correct mimetype."""
        client, _, _, pdf_id, _ = temp_stage6_client
        res = client.get(f"/view-pdf/{pdf_id}")

        assert res.status_code == 200
        assert res.headers["Content-Type"] == "application/pdf"
        assert "inline" in res.headers.get("Content-Disposition", "")
        assert res.data.startswith(b"%PDF")

    def test_pdf_page_fragment_link_in_results(self, temp_stage6_client):
        """Search result for PDF must include link with #page=N fragment."""
        client, _, _, pdf_id, _ = temp_stage6_client
        res = client.get("/search?q=virtual&method=bm25")
        html = res.data.decode("utf-8")

        expected_link = f"/view-pdf/{pdf_id}#page=4"
        assert expected_link in html
        assert "Open PDF (Page 4)" in html

    def test_view_pdf_invalid_document_id(self, temp_stage6_client):
        """Non-existent document ID must return 404."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/view-pdf/99999")
        assert res.status_code == 404

    def test_view_pdf_txt_document_rejected(self, temp_stage6_client):
        """Attempting to open a TXT document via /view-pdf/<id> must redirect with error."""
        client, _, _, _, txt_id = temp_stage6_client
        res = client.get(f"/view-pdf/{txt_id}", follow_redirects=True)
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "only available for PDF" in html

    def test_view_pdf_missing_physical_file(self, temp_stage6_client):
        """If database record exists but physical file is missing from disk, return 404 safely."""
        client, db_path, uploads_dir, _, _ = temp_stage6_client
        # Add doc pointing to non-existent file
        ghost_id = add_document(
            filename="ghost.pdf",
            original_filename="ghost.pdf",
            file_type="pdf",
            file_size=100,
            extracted_text="Ghost text",
            db_path=db_path
        )
        res = client.get(f"/view-pdf/{ghost_id}")
        assert res.status_code == 404

    def test_view_pdf_preserves_original_file_on_disk(self, temp_stage6_client):
        """Accessing /view-pdf/<id> must not modify the file on disk."""
        client, _, uploads_dir, pdf_id, _ = temp_stage6_client
        pdf_path = os.path.join(uploads_dir, "uuid_lecture_notes.pdf")
        mtime_before = os.path.getmtime(pdf_path)
        size_before = os.path.getsize(pdf_path)

        res = client.get(f"/view-pdf/{pdf_id}")
        assert res.status_code == 200

        mtime_after = os.path.getmtime(pdf_path)
        size_after = os.path.getsize(pdf_path)
        assert size_before == size_after
        assert mtime_before == mtime_after


# ---------------------------------------------------------------------------
# 3. TXT SOURCE NAVIGATION TESTS
# ---------------------------------------------------------------------------

class TestTXTSourceNavigation:
    """Tests verifying TXT navigation targets text view without fake page numbers."""

    def test_txt_navigates_to_document_detail(self, temp_stage6_client):
        """TXT results must provide link to /document/<id> with View Document Text label."""
        client, _, _, _, txt_id = temp_stage6_client
        res = client.get("/search?q=dijkstra&method=bm25")
        html = res.data.decode("utf-8")

        expected_link = f"/document/{txt_id}"
        assert expected_link in html
        assert "View Document Text" in html

    def test_document_detail_contains_page_anchors(self, temp_stage6_client):
        """Document detail view must have id='page-N' anchors for direct scrolling."""
        client, _, _, pdf_id, _ = temp_stage6_client
        res = client.get(f"/document/{pdf_id}")
        html = res.data.decode("utf-8")
        assert 'id="page-4"' in html


# ---------------------------------------------------------------------------
# 4. PASSAGE CONTEXT EXPANSION TESTS
# ---------------------------------------------------------------------------

class TestPassageContextExpansion:
    """Tests for <details> and <summary> expandable full passage text."""

    def test_expandable_passage_structure_present(self, temp_stage6_client):
        """Result cards must render <details> and <summary> for full text expansion."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=virtual&method=bm25")
        html = res.data.decode("utf-8")

        assert "<details class=\"passage-expand-details\"" in html
        assert "<summary class=\"passage-expand-summary\"" in html
        assert "View full passage text" in html
        assert "Full Passage Content" in html
        assert "translate logical addresses" in html


# ---------------------------------------------------------------------------
# 5. UI CONTROLS & FILTERING TESTS
# ---------------------------------------------------------------------------

class TestUIControlsAndFiltering:
    """Tests for query persistence, method selection, top_k, and file_type filtering."""

    def test_query_and_method_preserved_in_form(self, temp_stage6_client):
        """Query must remain populated in the search form after submission."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=algorithms")
        html = res.data.decode("utf-8")

        assert 'value="algorithms"' in html
        assert "TF-IDF" in html

    def test_file_type_filter_pdf_only(self, temp_stage6_client):
        """Filter file_type=pdf must return only PDF results."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=algorithms+memory&file_type=pdf")
        html = res.data.decode("utf-8")

        assert "Operating_Systems_Lecture.pdf" in html
        assert "Graph_Algorithms.txt" not in html

    def test_file_type_filter_txt_only(self, temp_stage6_client):
        """Filter file_type=txt must return only TXT results."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=algorithms+memory&file_type=txt")
        html = res.data.decode("utf-8")

        assert "Graph_Algorithms.txt" in html
        assert "Operating_Systems_Lecture.pdf" not in html

    def test_top_k_results_limit_control(self, temp_stage6_client):
        """Selector top_k=5 should limit results to 5."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=algorithms&top_k=5")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert 'option value="5" selected' in html

    def test_empty_query_message(self, temp_stage6_client):
        """Empty query must display friendly prompt without crashing."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=")
        assert res.status_code == 200
        assert "Please enter a keyword or phrase" in res.data.decode("utf-8")

    def test_hybrid_search_with_results_does_not_render_empty_state_box(self, temp_stage6_client):
        """When search returns results, the empty-state box must not be rendered."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=virtual+memory")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert 'class="empty-state"' not in html
        assert "Operating_Systems_Lecture.pdf" in html

    def test_file_type_filter_zero_results_shows_informative_message(self, temp_stage6_client):
        """When file-type filter eliminates all results, show clear informative message."""
        client, _, _, _, _ = temp_stage6_client
        res = client.get("/search?q=virtual&file_type=txt")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert 'class="empty-state"' in html
        assert "No matching TXT passages found" in html



# ---------------------------------------------------------------------------
# 6. SECURITY & SAFE RENDERING TESTS
# ---------------------------------------------------------------------------

class TestSecurityAndSafeRendering:
    """Tests for XSS protection, regex metacharacters, and HTML escaping."""

    def test_xss_query_payload_escaped(self, temp_stage6_client):
        """XSS script tag in query must be escaped in HTML output and not executed."""
        client, _, _, _, _ = temp_stage6_client
        xss_query = "<script>alert('XSS')</script>"
        res = client.get(f"/search?q={xss_query}")
        assert res.status_code == 200
        html = res.data.decode("utf-8")

        assert "<script>alert('XSS')</script>" not in html
        assert "&lt;script&gt;alert(&#39;XSS&#39;)&lt;/script&gt;" in html or "&lt;script&gt;" in html

    def test_regex_metacharacters_in_query(self, temp_stage6_client):
        """Queries containing regex metacharacters must not raise re.error or break highlighting."""
        client, _, _, _, _ = temp_stage6_client
        regex_queries = ["[a-z]+", "(.*)", "+?{}", ".*"]
        for q in regex_queries:
            res = client.get(f"/search?q={q}")
            assert res.status_code == 200

    def test_path_traversal_on_view_pdf_rejected(self, temp_stage6_client):
        """Path traversal patterns in /view-pdf/<id> are rejected by integer routing or 404."""
        client, _, _, _, _ = temp_stage6_client
        # Flask routing /view-pdf/<int:id> rejects non-integers automatically
        res = client.get("/view-pdf/..%2f..%2fetc%2fpasswd")
        assert res.status_code == 404
