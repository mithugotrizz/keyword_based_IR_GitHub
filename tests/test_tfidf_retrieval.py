"""
Unit and Integration Tests for TF-IDF Cosine Similarity Information Retrieval Engine.

Tests:
1. Inverted index creation and document frequency tracking
2. Term Frequency (TF) normalized calculation
3. Inverse Document Frequency (IDF) smoothed calculation
4. TF-IDF weight computation
5. Vector Space Model Cosine Similarity calculation
6. Relevance ranking in descending order
7. Deterministic tie-breaking
8. Edge cases: empty query, stopwords only, unknown terms, duplicate terms, zero norms
9. Passage metadata preservation (document_id, chunk_index, exact 1-based PDF page_number, word counts)
10. Source provenance and highlighted excerpt generation
"""

import math
import pytest
from search.indexing import InvertedIndex
from search.retrieval import (
    compute_tf,
    compute_idf,
    compute_cosine_similarity,
    search_tfidf,
    highlight_terms,
    generate_excerpt
)


@pytest.fixture
def sample_tfidf_index():
    """
    Creates an in-memory InvertedIndex populated with realistic passage chunks
    representing an educational Information Retrieval corpus.
    """
    index = InvertedIndex(use_stemmer=False)

    passages = [
        {
            "chunk_id": 101,
            "document_id": 1,
            "filename": "Operating_Systems_Concepts.pdf",
            "original_filename": "Operating_Systems_Concepts.pdf",
            "file_type": "pdf",
            "file_size": 20480,
            "upload_date": "2026-11-17 10:00:00",
            "page_number": 3,
            "chunk_index": 0,
            "chunk_text": "CPU process scheduling and CPU dispatching allocate processor time among active processes.",
            "token_count": 12
        },
        {
            "chunk_id": 102,
            "document_id": 1,
            "filename": "Operating_Systems_Concepts.pdf",
            "original_filename": "Operating_Systems_Concepts.pdf",
            "file_type": "pdf",
            "file_size": 20480,
            "upload_date": "2026-11-17 10:00:00",
            "page_number": 7,
            "chunk_index": 1,
            "chunk_text": "Virtual memory paging and page replacement algorithms resolve page faults in operating systems.",
            "token_count": 13
        },
        {
            "chunk_id": 201,
            "document_id": 2,
            "filename": "Database_Management_Systems.txt",
            "original_filename": "Database_Management_Systems.txt",
            "file_type": "txt",
            "file_size": 15360,
            "upload_date": "2026-11-17 10:05:00",
            "page_number": None,
            "chunk_index": 0,
            "chunk_text": "Relational database tables execute SQL queries. Relational database transactions maintain ACID properties.",
            "token_count": 12
        },
        {
            "chunk_id": 301,
            "document_id": 3,
            "filename": "Computer_Networks_Guide.pdf",
            "original_filename": "Computer_Networks_Guide.pdf",
            "file_type": "pdf",
            "file_size": 30720,
            "upload_date": "2026-11-17 10:10:00",
            "page_number": 12,
            "chunk_index": 0,
            "chunk_text": "TCP/IP routing protocols forward IP data packets across network routers and switches.",
            "token_count": 11
        }
    ]

    index.build_from_passages(passages)
    return index


def test_tf_calculation():
    """Verify TF formula: f(t, d) / total_terms(d)"""
    assert compute_tf(2, 10) == 0.2
    assert compute_tf(1, 4) == 0.25
    assert compute_tf(0, 10) == 0.0
    assert compute_tf(5, 0) == 0.0


def test_idf_calculation():
    """Verify smoothed IDF formula: ln(1 + N / DF)"""
    # N = 4, DF = 1 -> ln(1 + 4/1) = ln(5)
    idf_rare = compute_idf(1, 4)
    assert round(idf_rare, 4) == round(math.log(5), 4)

    # N = 4, DF = 4 -> ln(1 + 4/4) = ln(2)
    idf_common = compute_idf(4, 4)
    assert round(idf_common, 4) == round(math.log(2), 4)

    # IDF of rare term should be greater than common term
    assert idf_rare > idf_common

    # Edge cases
    assert compute_idf(0, 4) == 0.0
    assert compute_idf(1, 0) == 0.0


def test_cosine_similarity_calculation():
    """Verify cosine similarity calculation between query and passage vectors."""
    q_weights = {"cpu": 0.5, "scheduling": 0.5}
    d_weights = {"cpu": 0.5, "scheduling": 0.5}
    q_norm = math.sqrt(0.5**2 + 0.5**2)
    d_norm = math.sqrt(0.5**2 + 0.5**2)

    sim = compute_cosine_similarity(q_weights, d_weights, q_norm, d_norm)
    assert round(sim, 4) == 1.0  # Identical direction

    # Orthogonal vectors (no overlap)
    d_orthogonal = {"database": 0.8}
    d_ortho_norm = 0.8
    sim_ortho = compute_cosine_similarity(q_weights, d_orthogonal, q_norm, d_ortho_norm)
    assert sim_ortho == 0.0

    # Zero norm safety
    assert compute_cosine_similarity(q_weights, d_weights, 0.0, d_norm) == 0.0
    assert compute_cosine_similarity(q_weights, d_weights, q_norm, 0.0) == 0.0


def test_inverted_index_statistics(sample_tfidf_index):
    """Verify inverted index tracks DF, vocabulary, and total passages accurately."""
    idx = sample_tfidf_index
    assert idx.total_passages() == 4
    assert idx.total_documents() == 3

    # 'cpu' appears only in chunk 101
    assert idx.get_document_frequency("cpu") == 1
    assert idx.get_postings("cpu") == [101]
    assert idx.get_term_frequency("cpu", 101) == 2

    # 'database' appears in chunk 201
    assert idx.get_document_frequency("database") == 1
    assert idx.get_postings("database") == [201]


def test_search_single_keyword_ranking(sample_tfidf_index):
    """Searching for 'database' must return chunk 201 as top result with score > 0."""
    res = search_tfidf("database", sample_tfidf_index)
    assert res["total_results"] == 1
    top = res["results"][0]
    assert top["chunk_id"] == 201
    assert top["document_id"] == 2
    assert top["original_filename"] == "Database_Management_Systems.txt"
    assert top["file_type"] == "txt"
    assert top["page_number"] is None  # TXT has no page number
    assert top["score"] > 0.0
    assert top["score_type"] == "TF-IDF"
    assert "database" in top["matching_keywords"]


def test_search_pdf_page_citation(sample_tfidf_index):
    """Searching for 'virtual memory' must return chunk 102 with exact page number 7."""
    res = search_tfidf("virtual memory", sample_tfidf_index)
    assert res["total_results"] >= 1
    top = res["results"][0]
    assert top["chunk_id"] == 102
    assert top["document_id"] == 1
    assert top["original_filename"] == "Operating_Systems_Concepts.pdf"
    assert top["file_type"] == "pdf"
    assert top["page_number"] == 7  # 1-based PDF page citation
    assert "virtual" in top["matching_keywords"]
    assert "memory" in top["matching_keywords"]


def test_search_relevance_ordering(sample_tfidf_index):
    """
    Search for 'cpu process':
    Chunk 101 explicitly discusses CPU and process scheduling.
    Chunk 102 discusses virtual memory.
    Chunk 101 must rank ahead of other chunks.
    """
    res = search_tfidf("cpu process", sample_tfidf_index)
    assert res["total_results"] >= 1
    assert res["results"][0]["chunk_id"] == 101


def test_search_file_type_filter(sample_tfidf_index):
    """Test filtering results by PDF or TXT."""
    # Filter pdf only
    res_pdf = search_tfidf("relational database", sample_tfidf_index, file_type_filter="pdf")
    assert res_pdf["total_results"] == 0

    # Filter txt only
    res_txt = search_tfidf("relational database", sample_tfidf_index, file_type_filter="txt")
    assert res_txt["total_results"] == 1
    assert res_txt["results"][0]["file_type"] == "txt"


def test_search_empty_and_whitespace_query(sample_tfidf_index):
    """Empty queries should return zero results and an informative message."""
    res_empty = search_tfidf("", sample_tfidf_index)
    assert res_empty["total_results"] == 0
    assert "Please enter a keyword" in res_empty["message"]

    res_ws = search_tfidf("   \t  ", sample_tfidf_index)
    assert res_ws["total_results"] == 0
    assert "Please enter a keyword" in res_ws["message"]


def test_search_stopwords_only_query(sample_tfidf_index):
    """Queries with only stopwords should be rejected with helpful message."""
    res = search_tfidf("the of and in to", sample_tfidf_index)
    assert res["total_results"] == 0
    assert "only contained common stopwords" in res["message"]


def test_search_unknown_terms_query(sample_tfidf_index):
    """Queries for non-existent terms should yield 0 results gracefully."""
    res = search_tfidf("astrophysics quantum darkmatter", sample_tfidf_index)
    assert res["total_results"] == 0
    assert "No matching documents found" in res["message"]


def test_search_duplicate_repeated_tokens(sample_tfidf_index):
    """Repeated query terms should be handled properly without crash or score corruption."""
    res1 = search_tfidf("routing", sample_tfidf_index)
    res2 = search_tfidf("routing routing routing", sample_tfidf_index)

    assert res1["total_results"] == res2["total_results"] == 1
    assert res1["results"][0]["chunk_id"] == res2["results"][0]["chunk_id"]
    # Cosine similarity is length-normalized, so repeating identical tokens produces the exact same vector direction
    assert round(res1["results"][0]["score"], 4) == round(res2["results"][0]["score"], 4)


def test_deterministic_tie_breaking():
    """Verify tie breaking: score desc -> keyword count desc -> filename asc -> chunk index asc."""
    index = InvertedIndex(use_stemmer=False)
    index.add_passage(1, 1, "Beta.txt", "Beta.txt", "txt", "cloud computing virtualization", chunk_index=0)
    index.add_passage(2, 2, "Alpha.txt", "Alpha.txt", "txt", "cloud computing virtualization", chunk_index=0)

    res = search_tfidf("cloud computing", index)
    assert res["total_results"] == 2
    # Same score, same keyword count -> Alpha.txt should precede Beta.txt alphabetically
    assert res["results"][0]["original_filename"] == "Alpha.txt"
    assert res["results"][1]["original_filename"] == "Beta.txt"


def test_keyword_highlighting_and_excerpt():
    """Verify keyword highlighting with <mark class="search-highlight"> and excerpt generation."""
    text = "The kernel provides process scheduling and virtual memory management."
    terms = ["kernel", "scheduling"]
    highlighted = highlight_terms(text, terms)

    assert '<mark class="search-highlight">kernel</mark>' in highlighted
    assert '<mark class="search-highlight">scheduling</mark>' in highlighted

    excerpt = generate_excerpt(text, terms, max_length=50)
    assert '<mark class="search-highlight">' in excerpt
