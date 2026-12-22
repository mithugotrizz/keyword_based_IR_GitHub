"""
Unit tests for search/preprocessing.py.
Tests lowercase conversion, punctuation removal, tokenization,
stopword filtering, and edge cases.
"""

import pytest
from search.preprocessing import (
    to_lowercase,
    remove_punctuation_and_special,
    tokenize,
    remove_stopwords,
    preprocess_text,
    ENGLISH_STOPWORDS
)


def test_lowercase_conversion():
    assert to_lowercase("Information RETRIEVAL") == "information retrieval"
    assert to_lowercase("Python 3.11") == "python 3.11"
    assert to_lowercase("") == ""
    assert to_lowercase(None) == ""


def test_punctuation_removal():
    text = "Hello, World! This is a test: [A, B, & C]..."
    cleaned = remove_punctuation_and_special(text)
    assert "," not in cleaned
    assert "!" not in cleaned
    assert ":" not in cleaned
    assert "[" not in cleaned
    assert "&" not in cleaned
    assert cleaned.split() == ["Hello", "World", "This", "is", "a", "test", "A", "B", "C"]


def test_tokenization():
    text = "information retrieval search engine"
    tokens = tokenize(text)
    assert tokens == ["information", "retrieval", "search", "engine"]

    # Multiple whitespace handling
    spaced_text = "  multiple   spaces   between \n words\t "
    assert tokenize(spaced_text) == ["multiple", "spaces", "between", "words"]
    assert tokenize("") == []


def test_stopword_removal():
    tokens = ["the", "information", "and", "the", "database", "is", "present"]
    filtered = remove_stopwords(tokens)
    assert "the" not in filtered
    assert "and" not in filtered
    assert "is" not in filtered
    assert "information" in filtered
    assert "database" in filtered
    assert "present" in filtered


def test_preprocess_text_example_from_prompt():
    """
    Prompt requirement example:
    Input: "Information Retrieval is used to search relevant documents."
    Output: ["information", "retrieval", "search", "relevant", "documents"]
    """
    input_text = "Information Retrieval is used to search relevant documents."
    expected = ["information", "retrieval", "search", "relevant", "documents"]
    result = preprocess_text(input_text)
    assert result == expected


def test_preprocess_edge_cases():
    # Empty string
    assert preprocess_text("") == []
    assert preprocess_text("    ") == []

    # Only stopwords
    assert preprocess_text("is to be and or but") == []

    # Numbers and mixed alphanumeric
    result = preprocess_text("TCP/IP protocol v4 and v6 in 2026")
    assert "tcp" in result
    assert "ip" in result
    assert "protocol" in result
    assert "v4" in result
    assert "v6" in result
    assert "2026" in result
