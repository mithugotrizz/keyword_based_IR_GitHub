"""
Inverted Index Module for Passage-Level Information Retrieval.

Constructs and maintains an in-memory inverted index mapping vocabulary terms
to passage chunks with term frequencies, document frequencies, and passage metadata.
Provides fast statistical lookups for TF-IDF calculation and cosine similarity ranking.
Pure Python, zero-dependency, local and offline-ready.
"""

import math
from typing import Dict, List, Set, Any, Optional
from search.preprocessing import preprocess_text, preprocess_and_stem


class InvertedIndex:
    """
    In-Memory Passage-Level Inverted Index.

    Data Structures:
    - index: term -> {chunk_id: term_frequency}
    - doc_freqs: term -> int (number of passages containing term)
    - passages: chunk_id -> metadata dictionary
    - passage_term_freqs: chunk_id -> {term: term_frequency}
    - passage_lengths: chunk_id -> total_tokens_in_passage
    - passage_norms: chunk_id -> Euclidean (L2) norm of passage TF-IDF vector
    - N: total number of indexed passages
    """

    def __init__(self, use_stemmer: bool = False):
        self.use_stemmer = use_stemmer
        # Inverted index: term -> {chunk_id: frequency}
        self.index: Dict[str, Dict[int, int]] = {}
        # Document frequency: term -> count of passages containing term
        self.doc_freqs: Dict[str, int] = {}
        # Passage metadata: chunk_id -> dict
        self.passages: Dict[int, Dict[str, Any]] = {}
        # Per-passage term frequencies: chunk_id -> {term: frequency}
        self.passage_term_freqs: Dict[int, Dict[str, int]] = {}
        # Passage length (total tokens): chunk_id -> int
        self.passage_lengths: Dict[int, int] = {}
        # Precomputed L2 norms for cosine similarity: chunk_id -> float
        self.passage_norms: Dict[int, float] = {}
        # Total number of passages
        self.N: int = 0
        # Backward compatibility: set of indexed document IDs
        self.indexed_doc_ids: Set[int] = set()

    def clear(self) -> None:
        """Clear all entries in the inverted index."""
        self.index.clear()
        self.doc_freqs.clear()
        self.passages.clear()
        self.passage_term_freqs.clear()
        self.passage_lengths.clear()
        self.passage_norms.clear()
        self.N = 0
        self.indexed_doc_ids.clear()

    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text using the configured preprocessing pipeline."""
        if not text:
            return []
        if self.use_stemmer:
            return preprocess_and_stem(text)
        return preprocess_text(text, stem=False)

    def add_passage(
        self,
        chunk_id: int,
        document_id: int,
        filename: str,
        original_filename: str,
        file_type: str,
        chunk_text: str,
        page_number: Optional[int] = None,
        chunk_index: int = 0,
        token_count: Optional[int] = None,
        file_size: int = 0,
        upload_date: str = "",
        recompute_norms: bool = True
    ) -> None:
        """
        Tokenize a passage chunk and add its terms to the inverted index.
        """
        # If passage already indexed, remove first
        if chunk_id in self.passages:
            self._remove_passage_internal(chunk_id)

        tokens = self.tokenize_text(chunk_text)
        total_tokens = len(tokens) if tokens else 1

        # Count frequencies for this passage
        tf_map: Dict[str, int] = {}
        for token in tokens:
            tf_map[token] = tf_map.get(token, 0) + 1

        # Insert postings into inverted index
        for term, freq in tf_map.items():
            if term not in self.index:
                self.index[term] = {}
            self.index[term][chunk_id] = freq
            self.doc_freqs[term] = len(self.index[term])

        # Infer file_type if not given
        inferred_type = (file_type or "").lower()
        if not inferred_type:
            name_check = (original_filename or filename or "").lower()
            inferred_type = "pdf" if name_check.endswith(".pdf") else "txt"

        # Store passage metadata
        self.passages[chunk_id] = {
            "id": document_id,
            "document_id": document_id,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "filename": original_filename or filename,
            "original_filename": original_filename or filename,
            "file_type": inferred_type,
            "file_size": file_size,
            "upload_date": upload_date,
            "page_number": page_number,
            "chunk_text": chunk_text,
            "token_count": token_count or total_tokens,
            "tokens": tokens
        }

        self.passage_term_freqs[chunk_id] = tf_map
        self.passage_lengths[chunk_id] = total_tokens
        self.indexed_doc_ids.add(document_id)
        self.N = len(self.passages)

        if recompute_norms:
            self.recompute_all_norms()

    def _remove_passage_internal(self, chunk_id: int) -> None:
        """Internal helper to remove a passage chunk from index mappings."""
        if chunk_id not in self.passages:
            return

        tf_map = self.passage_term_freqs.get(chunk_id, {})
        for term in tf_map:
            if term in self.index and chunk_id in self.index[term]:
                del self.index[term][chunk_id]
                if not self.index[term]:
                    del self.index[term]
                    self.doc_freqs.pop(term, None)
                else:
                    self.doc_freqs[term] = len(self.index[term])

        self.passages.pop(chunk_id, None)
        self.passage_term_freqs.pop(chunk_id, None)
        self.passage_lengths.pop(chunk_id, None)
        self.passage_norms.pop(chunk_id, None)
        self.N = len(self.passages)

    def remove_document(self, document_id: int) -> int:
        """
        Remove all passage chunks belonging to a document ID.
        Returns the number of removed passages.
        """
        chunks_to_remove = [
            cid for cid, p in self.passages.items()
            if p.get("document_id") == document_id
        ]

        for cid in chunks_to_remove:
            self._remove_passage_internal(cid)

        self.indexed_doc_ids.discard(document_id)
        self.recompute_all_norms()
        return len(chunks_to_remove)

    remove_note = remove_document

    def build_from_passages(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Build the inverted index from a list of passage chunk dictionaries
        (e.g., from database.db.get_all_chunks_with_documents()).
        """
        self.clear()
        for c in chunks:
            cid = c.get("chunk_id") or c.get("id")
            doc_id = c.get("document_id")
            orig_filename = c.get("original_filename") or c.get("filename", "")
            file_type = c.get("file_type") or ("pdf" if orig_filename.lower().endswith(".pdf") else "txt")
            self.add_passage(
                chunk_id=cid,
                document_id=doc_id,
                filename=c.get("filename", orig_filename),
                original_filename=orig_filename,
                file_type=file_type,
                chunk_text=c.get("chunk_text", ""),
                page_number=c.get("page_number"),
                chunk_index=c.get("chunk_index", 0),
                token_count=c.get("token_count"),
                file_size=c.get("file_size", 0),
                upload_date=c.get("upload_date", ""),
                recompute_norms=False
            )
        self.recompute_all_norms()
        return self.N

    def build_from_database(self, db_path: Optional[str] = None) -> int:
        """
        Load all chunks joined with parent documents from SQLite and populate the index.
        """
        from database.db import get_all_chunks_with_documents
        chunks = get_all_chunks_with_documents(db_path=db_path)
        return self.build_from_passages(chunks)

    # -------------------------------------------------------------
    # Backward Compatibility Methods for Whole-Document / Notes API
    # -------------------------------------------------------------

    def add_document(self, doc_id: int, title: str, content: str) -> None:
        """
        Add a document as a passage chunk.
        Enables seamless backward compatibility with existing document-level unit tests.
        """
        name_check = (title or "").lower()
        file_type = "pdf" if name_check.endswith(".pdf") else "txt"
        self.add_passage(
            chunk_id=doc_id,
            document_id=doc_id,
            filename=title,
            original_filename=title,
            file_type=file_type,
            chunk_text=f"{title} {content}",
            page_number=None,
            chunk_index=0,
            token_count=len(f"{title} {content}".split())
        )

    add_note = add_document

    def update_document(self, doc_id: int, title: str, content: str) -> None:
        """Update an indexed document."""
        self.remove_document(doc_id)
        self.add_document(doc_id, title, content)

    update_note = update_document

    def build_from_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Build index from a list of document dicts (backward compatibility)."""
        self.clear()
        for doc in documents:
            doc_id = doc.get("id")
            title = doc.get("original_filename") or doc.get("filename") or doc.get("title", "")
            content = doc.get("extracted_text") or doc.get("content", "")
            name_check = (title or "").lower()
            file_type = doc.get("file_type") or ("pdf" if name_check.endswith(".pdf") else "txt")
            pages = doc.get("pages", [])
            page_num = pages[0]["page"] if pages else None
            self.add_passage(
                chunk_id=doc_id,
                document_id=doc_id,
                filename=title,
                original_filename=title,
                file_type=file_type,
                chunk_text=f"{title} {content}",
                page_number=page_num,
                chunk_index=0,
                token_count=len(f"{title} {content}".split()),
                recompute_norms=False
            )
        self.recompute_all_norms()

    build_from_notes = build_from_documents

    # -------------------------------------------------------------
    # Statistical Lookups for TF-IDF and Cosine Similarity
    # -------------------------------------------------------------

    def get_idf(self, term: str) -> float:
        """
        Calculate Inverse Document Frequency (IDF) for a term across all passages.
        Formula:
            IDF(t) = ln(1 + N / DF(t))
        Guarantees non-negative, smoothed IDF values.
        """
        if self.N <= 0:
            return 0.0
        term_clean = term.lower().strip()
        df = self.doc_freqs.get(term_clean, 0)
        if df <= 0:
            return 0.0
        return math.log(1.0 + (self.N / df))

    def get_tf(self, term: str, chunk_id: int) -> float:
        """
        Calculate Term Frequency (TF) of term t in passage chunk d.
        Formula:
            TF(t, d) = f(t, d) / total_terms(d)
        """
        tf_map = self.passage_term_freqs.get(chunk_id, {})
        freq = tf_map.get(term.lower().strip(), 0)
        if freq <= 0:
            return 0.0
        total_terms = self.passage_lengths.get(chunk_id, 1)
        return freq / total_terms if total_terms > 0 else 0.0

    def get_tf_idf(self, term: str, chunk_id: int) -> float:
        """
        Calculate TF-IDF weight for term t in passage chunk d.
        Formula:
            W(t, d) = TF(t, d) * IDF(t)
        """
        tf = self.get_tf(term, chunk_id)
        if tf <= 0.0:
            return 0.0
        idf = self.get_idf(term)
        return tf * idf

    def recompute_all_norms(self) -> None:
        """
        Precompute Euclidean (L2) norms for all passages to accelerate cosine similarity.
        ||d|| = sqrt( sum( W(t, d)^2 ) )
        """
        self.passage_norms.clear()
        for chunk_id, tf_map in self.passage_term_freqs.items():
            total_terms = self.passage_lengths.get(chunk_id, 1)
            sq_sum = 0.0
            for term, freq in tf_map.items():
                tf = freq / total_terms if total_terms > 0 else 0.0
                idf = self.get_idf(term)
                weight = tf * idf
                sq_sum += weight * weight
            self.passage_norms[chunk_id] = math.sqrt(sq_sum)

    def get_passage_norm(self, chunk_id: int) -> float:
        """Get precomputed Euclidean norm for a passage."""
        return self.passage_norms.get(chunk_id, 0.0)

    def get_postings(self, term: str) -> List[int]:
        """Return sorted list of passage chunk IDs containing the term."""
        term_clean = term.lower().strip()
        if term_clean in self.index:
            return sorted(list(self.index[term_clean].keys()))
        return []

    def get_term_frequency(self, term: str, chunk_id: int) -> int:
        """Return raw frequency count of term in passage chunk."""
        term_clean = term.lower().strip()
        if term_clean in self.index:
            return self.index[term_clean].get(chunk_id, 0)
        return 0

    def get_document_frequency(self, term: str) -> int:
        """Return number of passages containing term."""
        return self.doc_freqs.get(term.lower().strip(), 0)

    def total_passages(self) -> int:
        """Return total number of indexed passages."""
        return self.N

    def total_documents(self) -> int:
        """Return total number of unique documents indexed."""
        return len(self.indexed_doc_ids)

    def total_terms(self) -> int:
        """Return total number of unique vocabulary terms."""
        return len(self.index)

    def get_vocabulary(self) -> List[str]:
        """Return sorted list of all unique indexed vocabulary terms."""
        return sorted(list(self.index.keys()))

    def get_index_map(self) -> Dict[str, List[int]]:
        """Return IR textbook inverted index view: {term: [id_1, id_2, ...]}."""
        return {term: sorted(list(postings.keys())) for term, postings in self.index.items()}
