"""
Passage-Level Chunking Module for Smart Notes Search and Information Retrieval System.

Provides sentence-aware text chunking for PDF and TXT documents:
- Target chunk size: ~200 words (acceptable range: 150-250 words).
- Overlap: ~30 words between consecutive chunks.
- Sentence boundary detection: preserves punctuation and abbreviation context (e.g., Dr., Prof., e.g., i.e., D.C.).
- Long sentence safety: breaks sentences exceeding 250 words into clean sub-sentence units.
- PDF page tracking: chunks are strictly bounded to individual PDF pages with 1-based page numbers.
- TXT handling: chunks whole document with page_number = None (NULL).
- Character offsets: start_char and end_char strictly map to extracted_text slices.
"""

import re
from typing import List, Dict, Any, Optional

# Standard abbreviations that should not trigger false sentence boundaries
COMMON_ABBREVIATIONS = {
    'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'sr.', 'jr.', 'vs.', 'etc.',
    'e.g.', 'i.e.', 'al.', 'fig.', 'figs.', 'eq.', 'eqs.', 'ref.', 'refs.',
    'dept.', 'univ.', 'approx.', 'inc.', 'corp.', 'co.', 'no.', 'vol.',
    'd.c.', 'u.s.', 'u.k.', 'a.i.', 'i.r.', 'u.s.a.', 'e.u.', 'ch.', 'sec.',
    'jan.', 'feb.', 'mar.', 'apr.', 'jun.', 'jul.', 'aug.', 'sep.', 'oct.', 'nov.', 'dec.'
}

# Default configuration constants
TARGET_CHUNK_WORDS = 200
MIN_CHUNK_WORDS = 150
MAX_CHUNK_WORDS = 250
OVERLAP_WORDS = 30


def split_into_sentences(text: str, base_offset: int = 0) -> List[Dict[str, Any]]:
    r"""
    Split text into individual sentence units while preserving exact character offsets.
    
    A sentence boundary is detected by:
    1. Paragraph breaks (double newlines or lines containing only spaces: \n\s*\n+).
    2. Terminal punctuation (. ? !) optionally followed by closing quotes or parentheses,
       and followed by whitespace or end of string, provided:
       - The next character is NOT a lowercase letter.
       - The preceding token is NOT a known abbreviation (e.g. Dr., e.g., i.e.).
       - The preceding token is NOT a single-letter initial (e.g. A., J.) or multi-period acronym (e.g. D.C.).
    
    Returns:
        List of dicts: [
            {
                "text": str,
                "start_char": int,
                "end_char": int,
                "word_count": int
            }, ...
        ]
    """
    if not text or not text.strip():
        return []

    sentences: List[Dict[str, Any]] = []
    current_start = 0
    n = len(text)

    # Pattern matches terminal punctuation [.?!] with optional closing quote/bracket followed by whitespace/EOF,
    # or paragraph breaks \n\s*\n+
    pattern = re.compile(r'([.?!]["\'\)\u201d\u2019]?)(?:\s+|\Z)|(\n\s*\n+)')

    pos = 0
    while pos < n:
        match = pattern.search(text, pos)
        if not match:
            # Trailing text after last boundary
            raw_chunk = text[current_start:]
            chunk = raw_chunk.strip()
            if chunk:
                s_start = current_start + (len(raw_chunk) - len(raw_chunk.lstrip()))
                s_end = s_start + len(chunk)
                sentences.append({
                    "text": chunk,
                    "start_char": base_offset + s_start,
                    "end_char": base_offset + s_end,
                    "word_count": len(chunk.split())
                })
            break

        # Case 1: Paragraph break (\n\s*\n+)
        if match.group(2):
            end_punct = match.start(2)
            raw_chunk = text[current_start:end_punct]
            chunk = raw_chunk.strip()
            if chunk:
                s_start = current_start + (len(raw_chunk) - len(raw_chunk.lstrip()))
                s_end = s_start + len(chunk)
                sentences.append({
                    "text": chunk,
                    "start_char": base_offset + s_start,
                    "end_char": base_offset + s_end,
                    "word_count": len(chunk.split())
                })
            current_start = match.end(2)
            pos = current_start
            continue

        # Case 2: Punctuation match
        punct_match_end = match.end(1)
        full_match_end = match.end(0)

        # Check character following whitespace
        next_char = text[full_match_end:full_match_end + 1] if full_match_end < n else ""
        if next_char and next_char.islower():
            # Lowercase character following punctuation indicates an internal period, not sentence end
            pos = punct_match_end
            continue

        # Check preceding token against abbreviations and initials
        preceding_text = text[current_start:punct_match_end]
        words = preceding_text.split()
        if words:
            last_word = words[-1].lower().rstrip(")]}'\"\u201d\u2019")
            if last_word in COMMON_ABBREVIATIONS or re.match(r'^[a-z]\.$', last_word):
                pos = punct_match_end
                continue
            if re.match(r'^([a-z]\.)+$', last_word):
                pos = punct_match_end
                continue

        # Valid sentence boundary
        raw_chunk = text[current_start:punct_match_end]
        chunk = raw_chunk.strip()
        if chunk:
            s_start = current_start + (len(raw_chunk) - len(raw_chunk.lstrip()))
            s_end = s_start + len(chunk)
            sentences.append({
                "text": chunk,
                "start_char": base_offset + s_start,
                "end_char": base_offset + s_end,
                "word_count": len(chunk.split())
            })
        current_start = full_match_end
        pos = full_match_end

    return sentences


def handle_long_sentences(
    sentences: List[Dict[str, Any]],
    source_text: str,
    base_offset: int = 0,
    max_words: int = 200
) -> List[Dict[str, Any]]:
    """
    Safely split any single sentence that exceeds max_words into sub-sentence pieces,
    ensuring character offsets exactly reflect slices within source_text.
    """
    result: List[Dict[str, Any]] = []

    for s in sentences:
        if s["word_count"] <= max_words:
            result.append(s)
            continue

        # Split long sentence by word slices of length max_words
        words = s["text"].split()
        sub_start_idx = 0
        search_start = s["start_char"] - base_offset

        while sub_start_idx < len(words):
            sub_words = words[sub_start_idx:sub_start_idx + max_words]
            first_w = sub_words[0]
            last_w = sub_words[-1]

            # Locate first word in source_text
            p1 = source_text.find(first_w, search_start)
            if p1 == -1:
                p1 = search_start

            # Locate end of last word
            p2 = p1
            for w in sub_words:
                found = source_text.find(w, p2)
                if found != -1:
                    p2 = found + len(w)
                else:
                    p2 = p2 + len(w)

            sub_slice = source_text[p1:p2]
            result.append({
                "text": sub_slice,
                "start_char": base_offset + p1,
                "end_char": base_offset + p2,
                "word_count": len(sub_words)
            })
            search_start = p2
            sub_start_idx += max_words

    return result


def chunk_sentences(
    sentences: List[Dict[str, Any]],
    source_text: str,
    base_offset: int = 0,
    target_words: int = TARGET_CHUNK_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
    max_words: int = MAX_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS
) -> List[Dict[str, Any]]:
    """
    Assemble sentence units into passage chunks using a sentence-aware sliding window.
    
    Algorithm:
    1. If all sentences in the text block sum to <= max_words, emit a single chunk.
    2. Otherwise, accumulate sentences from curr_idx forward until words_accum reaches
       or exceeds target_words (or adding next would exceed max_words).
    3. If trailing sentences at the end of the document have <= 50 words and fit within
       max_words (+ small tolerance), absorb them into the final chunk to avoid tiny orphan chunks.
    4. Slices chunk_text directly from source_text[start_char:end_char] to preserve layout.
    5. Calculates overlap_words by stepping backward from the last accumulated sentence.
    6. Ensures strictly forward progress (next_idx > curr_idx) to prevent infinite loops.
    """
    if not sentences:
        return []

    total_words = sum(s["word_count"] for s in sentences)
    # If all sentences together fit into max_words, return a single chunk
    if total_words <= max_words:
        s_char = sentences[0]["start_char"]
        e_char = sentences[-1]["end_char"]
        chunk_slice = source_text[s_char - base_offset:e_char - base_offset]
        return [{
            "chunk_text": chunk_slice,
            "start_char": s_char,
            "end_char": e_char,
            "token_count": total_words
        }]

    chunks: List[Dict[str, Any]] = []
    n = len(sentences)
    curr_idx = 0

    while curr_idx < n:
        chunk_sentences_list: List[Dict[str, Any]] = []
        words_accum = 0
        end_idx = curr_idx

        while end_idx < n:
            s = sentences[end_idx]
            # Stop if adding next sentence exceeds max_words and we already have at least 1 sentence
            if chunk_sentences_list and (words_accum + s["word_count"] > max_words):
                break

            chunk_sentences_list.append(s)
            words_accum += s["word_count"]
            end_idx += 1

            if words_accum >= target_words:
                # If target is reached and the next sentence still fits comfortably
                if end_idx < n and (words_accum + sentences[end_idx]["word_count"] <= target_words + 20):
                    chunk_sentences_list.append(sentences[end_idx])
                    words_accum += sentences[end_idx]["word_count"]
                    end_idx += 1
                break

        # Absorb trailing sentences if very short to avoid orphan chunks (< 50 words)
        remaining_words = sum(sentences[j]["word_count"] for j in range(end_idx, n))
        if 0 < remaining_words <= 50 and (words_accum + remaining_words <= max_words + 30):
            for j in range(end_idx, n):
                chunk_sentences_list.append(sentences[j])
                words_accum += sentences[j]["word_count"]
            end_idx = n

        s_char = chunk_sentences_list[0]["start_char"]
        e_char = chunk_sentences_list[-1]["end_char"]
        chunk_slice = source_text[s_char - base_offset:e_char - base_offset]

        chunks.append({
            "chunk_text": chunk_slice,
            "start_char": s_char,
            "end_char": e_char,
            "token_count": len(chunk_slice.split())
        })

        if end_idx >= n:
            break

        # Compute overlap start by stepping backwards from end_idx - 1
        overlap_accum = 0
        overlap_start = end_idx - 1
        for back_i in range(end_idx - 1, curr_idx, -1):
            overlap_accum += sentences[back_i]["word_count"]
            overlap_start = back_i
            if overlap_accum >= overlap_words:
                break

        # Strictly advance to avoid loops
        next_idx = max(curr_idx + 1, overlap_start)
        if next_idx >= end_idx:
            next_idx = end_idx
        curr_idx = next_idx

    return chunks


def chunk_document(
    extracted_text: str,
    pages_data: Optional[List[Dict[str, Any]]] = None,
    file_type: str = "txt",
    doc_id: Optional[int] = None,
    target_words: int = TARGET_CHUNK_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
    max_words: int = MAX_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS
) -> List[Dict[str, Any]]:
    """
    Main entry point for document text chunking.
    
    Parameters:
        extracted_text: Full extracted text of the document.
        pages_data: Optional list of page dicts [{'page': 1, 'text': '...'}, ...].
        file_type: 'pdf' or 'txt'.
        doc_id: Optional document ID foreign key.
        target_words: Target word count per chunk (~200 words).
        min_words: Minimum acceptable word count (~150 words).
        max_words: Maximum acceptable word count (~250 words).
        overlap_words: Overlap between consecutive chunks (~30 words).
        
    Returns:
        List of chunk dicts ready for SQLite insertion:
        [
            {
                "document_id": int or None,
                "chunk_index": int (0-based sequential),
                "page_number": int or None (1-based for PDF, None for TXT),
                "chunk_text": str,
                "token_count": int,
                "start_char": int,
                "end_char": int
            }, ...
        ]
    """
    if not extracted_text or not extracted_text.strip():
        return []

    chunks: List[Dict[str, Any]] = []
    chunk_index = 0

    # PDF with page metadata: chunk page-by-page preserving 1-based page numbers
    if file_type.lower() == "pdf" and pages_data:
        current_offset = 0
        for p_entry in pages_data:
            p_num = p_entry.get("page")
            p_text = p_entry.get("text", "")
            if not p_text or not p_text.strip():
                continue

            # Locate page text within full extracted_text to compute global offsets
            p_start = extracted_text.find(p_text, current_offset)
            if p_start == -1:
                p_start = current_offset
            current_offset = p_start + len(p_text)

            sentences = split_into_sentences(p_text, base_offset=p_start)
            sentences = handle_long_sentences(
                sentences=sentences,
                source_text=extracted_text,
                base_offset=0,
                max_words=max_words
            )
            page_chunks = chunk_sentences(
                sentences=sentences,
                source_text=extracted_text,
                base_offset=0,
                target_words=target_words,
                min_words=min_words,
                max_words=max_words,
                overlap_words=overlap_words
            )

            for ch in page_chunks:
                chunks.append({
                    "document_id": doc_id,
                    "chunk_index": chunk_index,
                    "page_number": p_num,
                    "chunk_text": ch["chunk_text"],
                    "token_count": ch["token_count"],
                    "start_char": ch["start_char"],
                    "end_char": ch["end_char"]
                })
                chunk_index += 1

    else:
        # TXT files (or PDF without page data): chunk full text with page_number = None
        sentences = split_into_sentences(extracted_text, base_offset=0)
        sentences = handle_long_sentences(
            sentences=sentences,
            source_text=extracted_text,
            base_offset=0,
            max_words=max_words
        )
        doc_chunks = chunk_sentences(
            sentences=sentences,
            source_text=extracted_text,
            base_offset=0,
            target_words=target_words,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words
        )

        for ch in doc_chunks:
            chunks.append({
                "document_id": doc_id,
                "chunk_index": chunk_index,
                "page_number": None,
                "chunk_text": ch["chunk_text"],
                "token_count": ch["token_count"],
                "start_char": ch["start_char"],
                "end_char": ch["end_char"]
            })
            chunk_index += 1

    return chunks
