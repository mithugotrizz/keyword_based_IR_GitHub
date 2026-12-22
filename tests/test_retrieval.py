"""
Unit tests for search/retrieval.py.
Tests keyword matching, TF relevance score calculation, ranking order,
empty query handling, stopword query handling, excerpt generation, and safe highlighting.
"""

import pytest
from search.indexing import InvertedIndex
from search.retrieval import search_notes, generate_excerpt, highlight_terms


@pytest.fixture
def sample_notes_index():
    notes = [
        {
            "id": 1,
            "title": "Information Retrieval System Concepts",
            "category": "Information Retrieval",
            "content": "An information retrieval system retrieves relevant documents from a database.",
            "created_at": "2026-11-04 10:00:00"
        },
        {
            "id": 2,
            "title": "Database Management System Fundamentals",
            "category": "Database",
            "content": "A database management system manages data. Relational database systems utilize SQL for database queries.",
            "created_at": "2026-11-04 10:05:00"
        },
        {
            "id": 3,
            "title": "Operating System Architecture",
            "category": "Operating Systems",
            "content": "An operating system controls CPU scheduling, processes, and virtual memory.",
            "created_at": "2026-11-04 10:10:00"
        }
    ]
    index = InvertedIndex()
    index.build_from_notes(notes)
    notes_lookup = {n["id"]: n for n in notes}
    return index, notes_lookup


def test_search_single_matching_term(sample_notes_index):
    index, lookup = sample_notes_index
    res = search_notes("memory", index, lookup)

    assert res["total_results"] == 1
    assert res["results"][0]["id"] == 3
    assert "memory" in res["results"][0]["matching_keywords"]
    assert res["results"][0]["score"] >= 1


def test_search_ranking_by_term_frequency(sample_notes_index):
    """
    Query 'database':
    Note 2 mentions 'database' 4 times (title + content: 'Database', 'database', 'database', 'database').
    Note 1 mentions 'database' 1 time in content.
    Note 2 must rank #1 with a higher score than Note 1.
    """
    index, lookup = sample_notes_index
    res = search_notes("database", index, lookup)

    assert res["total_results"] == 2
    top_result = res["results"][0]
    second_result = res["results"][1]

    assert top_result["id"] == 2
    assert second_result["id"] == 1
    assert top_result["score"] > second_result["score"]


def test_search_multi_keyword(sample_notes_index):
    index, lookup = sample_notes_index
    res = search_notes("operating system", index, lookup)

    assert res["total_results"] >= 1
    assert res["results"][0]["id"] == 3
    assert "operating" in res["results"][0]["matching_keywords"]
    assert "system" in res["results"][0]["matching_keywords"]


def test_search_case_insensitivity(sample_notes_index):
    index, lookup = sample_notes_index
    res_lower = search_notes("database", index, lookup)
    res_upper = search_notes("DATABASE", index, lookup)
    res_mixed = search_notes("DaTaBaSe", index, lookup)

    assert res_lower["total_results"] == res_upper["total_results"] == res_mixed["total_results"]
    assert res_lower["results"][0]["id"] == res_upper["results"][0]["id"]


def test_search_no_matching_terms(sample_notes_index):
    index, lookup = sample_notes_index
    res = search_notes("quantum computing blockchain", index, lookup)

    assert res["total_results"] == 0
    assert len(res["results"]) == 0
    assert res["message"] is not None
    assert "No matching" in res["message"]


def test_search_empty_query(sample_notes_index):
    index, lookup = sample_notes_index
    res_empty = search_notes("", index, lookup)
    assert res_empty["total_results"] == 0
    assert "Please enter a keyword" in res_empty["message"]

    res_spaces = search_notes("     ", index, lookup)
    assert res_spaces["total_results"] == 0
    assert "Please enter a keyword" in res_spaces["message"]


def test_search_stopwords_only(sample_notes_index):
    index, lookup = sample_notes_index
    res = search_notes("the is an of and", index, lookup)

    assert res["total_results"] == 0
    assert "only contained common stopwords" in res["message"]


def test_search_empty_database():
    empty_index = InvertedIndex()
    empty_lookup = {}
    res = search_notes("operating system", empty_index, empty_lookup)

    assert res["total_results"] == 0
    assert "currently empty" in res["message"]


def test_excerpt_generation_and_highlighting():
    content = "Computer networks rely on routers to forward data packets across communication links."
    terms = ["routers", "packets"]
    excerpt = generate_excerpt(content, terms)

    assert '<mark class="search-highlight">routers</mark>' in excerpt
    assert '<mark class="search-highlight">packets</mark>' in excerpt


def test_safe_html_escaping():
    malicious_text = "<script>alert('xss')</script> and database"
    terms = ["database"]
    highlighted = highlight_terms(malicious_text, terms)

    assert "<script>" not in highlighted
    assert "&lt;script&gt;" in highlighted
    assert '<mark class="search-highlight">database</mark>' in highlighted
