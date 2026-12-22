"""
Unit tests for search/indexing.py.
Tests inverted index construction, dynamic additions, modifications,
deletions, term frequencies, and postings lists.
"""

import pytest
from search.indexing import InvertedIndex


def test_inverted_index_initialization():
    index = InvertedIndex()
    assert index.total_terms() == 0
    assert index.total_documents() == 0
    assert index.get_postings("unknown") == []
    assert index.get_term_frequency("unknown", 1) == 0


def test_index_single_note():
    index = InvertedIndex()
    index.add_note(1, "Operating System", "Process scheduling and memory management in an operating system.")

    assert index.total_documents() == 1
    assert 1 in index.get_postings("operating")
    assert 1 in index.get_postings("system")
    assert 1 in index.get_postings("memory")
    assert index.get_term_frequency("operating", 1) == 2
    assert index.get_term_frequency("system", 1) == 2


def test_index_multiple_notes_and_mapping():
    """
    Verify inverted index mapping example from specification:
    information -> [1, 3]
    retrieval -> [1, 2]
    database -> [2, 4]
    """
    index = InvertedIndex()
    notes = [
        {"id": 1, "title": "Information Retrieval", "content": "Techniques for retrieval."},
        {"id": 2, "title": "Database Retrieval", "content": "Searching in a database."},
        {"id": 3, "title": "Information Systems", "content": "Managing enterprise information."},
        {"id": 4, "title": "Database Design", "content": "Relational database tables."}
    ]
    index.build_from_notes(notes)

    assert index.get_postings("information") == [1, 3]
    assert index.get_postings("retrieval") == [1, 2]
    assert index.get_postings("database") == [2, 4]
    assert index.total_documents() == 4


def test_dynamic_add_note():
    index = InvertedIndex()
    index.add_note(1, "Data Structures", "Arrays and Linked Lists")
    assert index.get_postings("arrays") == [1]

    # Add a second note
    index.add_note(2, "Advanced Data Structures", "Trees and Hash tables and Arrays")
    assert index.get_postings("arrays") == [1, 2]
    assert index.get_postings("trees") == [2]
    assert index.total_documents() == 2


def test_dynamic_update_note():
    index = InvertedIndex()
    index.add_note(1, "Original Title", "Original keyword network")
    assert index.get_postings("network") == [1]
    assert index.get_postings("security") == []

    # Update note to mention security instead of network
    index.update_note(1, "Updated Title", "Security algorithms in modern systems")
    assert index.get_postings("network") == []
    assert index.get_postings("security") == [1]


def test_dynamic_remove_note():
    index = InvertedIndex()
    index.add_note(1, "Computer Networks", "Routers and switches in networks.")
    index.add_note(2, "Operating Systems", "Process threads in operating systems.")

    assert index.get_postings("networks") == [1]
    assert index.total_documents() == 2

    # Remove note 1
    index.remove_note(1)
    assert index.get_postings("networks") == []
    assert index.get_postings("operating") == [2]
    assert index.total_documents() == 1

    # Removing non-existent note should not raise an error
    index.remove_note(999)
    assert index.total_documents() == 1


def test_clear_index():
    index = InvertedIndex()
    index.add_note(1, "Test Note", "Testing clear method")
    assert index.total_documents() == 1
    index.clear()
    assert index.total_documents() == 0
    assert index.total_terms() == 0
