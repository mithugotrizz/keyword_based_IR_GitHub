# Smart Notes Search and Information Retrieval System

A lightweight, textbook-compliant, privacy-preserving **Information Retrieval (IR)** web application built with **Python 3**, **Flask**, **PyMuPDF**, and an in-memory **Passage-Level Inverted Index** utilizing **Term Frequency - Inverse Document Frequency (TF-IDF)** and the **Vector Space Model with Cosine Similarity**.

The system ingests educational **PDF (.pdf)** and **plain text (.txt)** notes, segments them into sentence-aware passage chunks, and retrieves relevant passages with academic source citations, exact 1-based PDF page numbers, word counts, highlighted keywords, expandable passage context, and secure inline PDF streaming (`#page=N`).

> **Academic Rigor:** This project implements classical, deterministic Information Retrieval algorithms based on Salton, Wong, and Yang's Vector Space Model (1975). It runs **100% locally on standard commodity hardware** and operates **without any Large Language Models (LLMs), AI APIs, neural embedding models, or cloud dependencies**.

---

## 1. Problem Statement

University students, researchers, and technical professionals accumulate extensive collections of educational course notes, lecture slides, and technical documentation in PDF and TXT formats. Retrieving relevant information from digital notes repositories poses three fundamental challenges:

1. **Monolithic Document Retrieval:** Classical desktop search utilities return entire 40–60 page files. Returning the entire file forces the student to manually sift through thousands of words to locate the relevant answer.
2. **Lack of Provenance & Context:** Students require exact source attribution (which document, which specific page, and which paragraph) to reference notes during revision and academic research.
3. **Cloud Privacy and Hardware Barriers:** Modern neural search engines often require paid cloud APIs, external vector databases, or high-end GPU clusters. Educational settings require a privacy-preserving, local, offline search solution capable of executing efficiently on standard student laptops with zero API costs.

---

## 2. Project Objectives

The primary objective is to design, implement, test, and deploy a self-contained, transparent, and academically explainable **Information Retrieval System**:

- **Multi-Format Local Ingestion:** Ingest `.pdf` and `.txt` documents up to 10 MB with a strict maximum limit of 5 documents.
- **Local Text Extraction:** Extract text page-by-page using PyMuPDF without OCR or remote APIs, resolving broken line-end hyphens and normalizing whitespace.
- **Sentence-Aware Passage Segmentation:** Segment documents into coherent passages (~150–250 words, 30-word overlap) preserving sentence boundaries and exact 1-based PDF page numbers.
- **Passage-Level Inverted Index:** Maintain an in-memory inverted index mapping vocabulary terms to passage chunk identifiers and term frequency statistics.
- **TF-IDF & Cosine Similarity Ranking:** Rank matching passages by calculating TF-IDF vectors and Cosine Similarity in the Vector Space Model using pure Python's built-in `math` module.
- **Source Traceability & Inline PDF Streaming:** Display source citations (`Document | Page | Passage # | Length`) with expandable `<details>` passage blocks and direct inline PDF streaming via `/view-pdf/<id>#page=N`.

---

## 3. Technology Stack

| Layer | Technology | Version | Purpose in Application |
|---|---|---|---|
| **Programming Language** | Python | 3.10+ | Core language for backend, algorithms, extraction, and testing |
| **Web Framework** | Flask | 3.0+ | Lightweight HTTP routing, session management, RESTful endpoints |
| **Templating Engine** | Jinja2 | 3.1+ | Server-side HTML rendering of dashboard, search results, and details |
| **Document Processing** | PyMuPDF (`fitz`) | 1.24+ | Local, page-by-page PDF text extraction without OCR |
| **Encoding Normalizer** | Charset-Normalizer | 3.3+ | Multi-encoding ladder for `.txt` files (UTF-8, UTF-8-BOM, UTF-16, Latin-1) |
| **Database** | SQLite 3 | Built-in | Embedded relational storage for documents and passage chunks (`data/documents.db`) |
| **Mathematics Engine** | Python `math` | Built-in | Fast logarithmic IDF and Euclidean vector normalization (zero external math libraries) |
| **Frontend** | HTML5 / CSS3 / Vanilla JS | - | Academic responsive interface, native `<details>` expanders, `<mark>` highlights |
| **Test Framework** | pytest | 8.0+ | Automated test suite verifying extraction, indexing, ranking, and security |

---

## 4. System Architecture

```
[ User Upload: PDF / TXT ]  (Max 5 Docs, 10 MB per file)
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 1. Local Extraction Engine (search/extractor.py)       │
│    - PyMuPDF page-by-page extraction for PDF           │
│    - Multi-encoding detection ladder for TXT           │
│    - Hyphenation repair: 'schedul-\ning' -> 'scheduling'│
│    - Rejection of empty or scanned image-only PDFs     │
└────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 2. Passage Segmentation Engine (search/chunking.py)    │
│    - Sentence Boundary Detection (regex lookbehinds)   │
│    - Target chunk size: ~150-250 words, 30-word overlap│
│    - Preserves exact 1-based PDF page numbers          │
└────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Database Persistence (database/db.py)               │
│    - SQLite database: data/documents.db                │
│    - 'documents' table (metadata, raw text, pages JSON)│
│    - 'document_chunks' table (passages, page numbers)  │
└────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 4. Inverted Index Engine (search/indexing.py)          │
│    - In-Memory term -> {chunk_id: frequency} postings  │
│    - Document Frequency DF(t) and collection size N    │
│    - Precomputed L2 norms for fast vector search       │
└────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 5. TF-IDF & Cosine Retrieval (search/retrieval.py)     │
│    - Query tokenization & TF-IDF vector generation     │
│    - Dot product and Cosine Similarity calculation     │
│    - Descending relevance ranking & tie-breaking       │
│    - Safe HTML escaping and keyword highlighting       │
└────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────┐
│ 6. Academic Results Interface (templates/)             │
│    - Source Reference (Document | Page | Passage #)    │
│    - Relevance score badge: Score: TF-IDF: 0.XXXX      │
│    - Expandable passage context (<details>)            │
│    - Inline PDF viewer streaming (/view-pdf/id#page=N) │
└────────────────────────────────────────────────────────┘
```

---

## 5. Information Retrieval Workflow & Mathematical Formulation

### 5.1. Text Preprocessing Pipeline (`search/preprocessing.py`)
1. **Case Folding:** Converts characters to lowercase.
2. **Unicode Normalization:** Applies NFKC normalization to standardize character representations.
3. **Punctuation & Noise Removal:** Strips formatting punctuation while using symbol-aware regex lookarounds to protect technical tokens (`C++`, `C#`, `.NET`, `TCP/IP`, `Node.js`).
4. **Stop-Word Removal:** Filters out common English non-informative terms (`the`, `is`, `at`, `which`).
5. **Morphological Stemming:** Applies Martin Porter's standard suffix stripping algorithm (1980) to normalize morphological variants (`retrieval`/`retrieving` $\to$ `retriev`).

---

### 5.2. Inverted Index Data Structure (`search/indexing.py`)
The inverted index maps every unique vocabulary term $t$ to the passage chunks $d$ containing it, alongside its within-passage frequency $f(t, d)$:

$$\text{Index}[t] = \{ d_1: f(t, d_1), \; d_2: f(t, d_2), \; \dots \}$$

The index also tracks:
- **Collection Size ($N$):** Total number of indexed passage chunks across all uploaded documents.
- **Document Frequency ($\text{DF}(t)$):** Number of distinct passages containing term $t$:
  $$\text{DF}(t) = |\text{Index}[t]|$$
- **Passage Length ($|d|$):** Total number of tokens in passage $d$.

---

### 5.3. TF-IDF Weighting Formulation
The application implements normalized Term Frequency and smoothed Inverse Document Frequency:

1. **Normalized Term Frequency ($\text{TF}$):**
   $$\text{TF}(t, d) = \frac{f(t, d)}{|d|}$$
   $$\text{TF}(t, q) = \frac{f(t, q)}{|q|}$$
   *Where $f(t, d)$ is the frequency of term $t$ in passage $d$, and $|d|$ is the total number of terms in passage $d$.*

2. **Smoothed Inverse Document Frequency ($\text{IDF}$):**
   $$\text{IDF}(t) = \ln\left(1 + \frac{N}{\text{DF}(t)}\right)$$
   *Since $N \ge 1$ and $1 \le \text{DF}(t) \le N$, $1 + \frac{N}{\text{DF}(t)} > 1$, guaranteeing that $\text{IDF}(t) > 0$ for all valid vocabulary terms with numerical stability.*

3. **TF-IDF Weight ($W$):**
   $$W(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$
   $$W(t, q) = \text{TF}(t, q) \times \text{IDF}(t)$$

---

### 5.4. Vector Space Model & Cosine Similarity Ranking
Both the search query $q$ and each candidate passage $d$ are represented as high-dimensional vectors in the vocabulary space $\mathbf{V}$. Relevance is evaluated using Cosine Similarity, measuring the cosine of the angle between query vector $\vec{q}$ and passage vector $\vec{d}$:

$$\text{Cosine Similarity}(q, d) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \times \|\vec{d}\|} = \frac{\sum_{t \in q \cap d} W(t, q) \times W(t, d)}{\sqrt{\sum_{t \in q} W(t, q)^2} \times \sqrt{\sum_{t \in d} W(t, d)^2}}$$

#### Edge Case Handling & Deterministic Tie-Breaking:
- **Empty Query or Whitespace:** Handled gracefully with prompt: *"Please enter a keyword or phrase to search."*
- **Stopwords Only:** Returns: *"Your search only contained common stopwords. Please try more descriptive keywords."*
- **Unknown Terms / No Overlap:** Handled cleanly returning 0 results without server error.
- **Zero Vector:** If $\|\vec{q}\| = 0$ or $\|\vec{d}\| = 0$, returns score $0.0$.
- **Tie-Breaking Priority:**
  1. Highest Cosine Similarity score (descending)
  2. Number of distinct matched keywords (descending)
  3. Original filename alphabetical order (ascending)
  4. Passage chunk index (ascending)

---

## 6. System Boundaries & Constraints

- **Supported Document Formats:** `.pdf` (text-based PDF) and `.txt` (plain text with UTF-8, UTF-16, or Latin-1 encodings).
- **Document Capacity Limit:** Maximum **5 documents** total in the repository.
- **File Size Limit:** Maximum **10 MB** per individual file.
- **Scanned Document Handling:** Optical Character Recognition (OCR) is deliberately excluded. Scanned or image-only PDFs lacking an extractable digital text layer are safely rejected upon upload with clear feedback.
- **Security Containment:** PDF streaming endpoint `/view-pdf/<id>` uses canonical path containment (`os.path.commonpath`), explicitly blocking directory traversal (`../`) and sibling-directory prefix confusion.

---

## 7. Installation & Setup

### Prerequisites
- Python 3.10, 3.11, or 3.12 (64-bit recommended)
- Windows, macOS, or Linux

### Step 1: Navigate to Project Directory
```powershell
cd "path\to\your\cloned-repository"
```

### Step 2: Create and Activate Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

*Contents of `requirements.txt`:*
```text
Flask>=3.0.0
PyMuPDF>=1.24.0
pytest>=8.0.0,<9.0.0
charset-normalizer>=3.3.0
```

---

## 8. Running the Application

The app starts locally with debugging disabled. By default, each process generates a new signing key, so sessions expire when the app restarts. To keep sessions across restarts or share them across workers, set `FLASK_SECRET_KEY` in the server environment to a random secret. Keep it out of Git.

### Option A: Using the Windows Launcher Script
Double-click `run.bat` or execute in PowerShell:
```powershell
.\run.bat
```

### Option B: Direct Python Execution
```powershell
.\venv\Scripts\activate
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5000/
```

---

## 9. Running the Automated Test Suite

The project includes an extensive automated regression suite built with `pytest`:

```powershell
.\venv\Scripts\activate
pytest -v
```

### Test Coverage Highlights:
- **142 automated tests passing** across 10 active test modules:
  - `test_database_and_app.py`: SQLite document CRUD, routes, flash messages, 404/413 handlers.
  - `test_document_search.py`: PDF/TXT text extraction, 5-document limit enforcement, empty PDF rejection.
  - `test_indexing.py`: Inverted index construction, dynamic additions, removals, and vocabulary mapping.
  - `test_preprocessing.py`: Lowercase conversion, regex tokenization, stopword filtering, Porter stemmer.
  - `test_retrieval.py`: Query processing, matching keyword identification, excerpt extraction.
  - `test_stage1_advanced_extraction.py`: Encoding ladder (UTF-8-BOM, UTF-16, Latin-1), hyphenation repair.
  - `test_stage2_chunking.py`: Sentence boundary detection, 150-250 word target, 30-word overlap, page tracking.
  - `test_stage6_1_pdf_security.py`: Canonical path containment, traversal injection protection, inline streaming.
  - `test_stage6_source_ui.py`: Academic provenance citation, 1-based page number badges, `<details>` expander.
  - `test_tfidf_retrieval.py`: TF, IDF, Cosine Similarity formulas, relevance ordering, deterministic tie-breaking.

---

## 10. Limitations & Future Scope

### Current Limitations:
- **Exact Vocabulary Match:** As a pure lexical Vector Space Model, terms that do not share stems or exact characters will not match (e.g., searching for *"automobile"* will not retrieve passages containing only *"car"* unless expanded).
- **Non-OCR Ingestion:** Scanned image-only PDFs are rejected to maintain zero external heavyweight dependencies.

### Future Scope:
- **Synonym Expansion:** Incorporating WordNet synset expansion to address vocabulary mismatch while preserving 100% offline local execution.
- **Multi-Term Phrase Queries:** Implementing positional inverted indexes to support exact phrase search (e.g., `"operating system"`).
- **Relevance Feedback:** Adding Rocchio relevance feedback allowing users to mark retrieved passages as relevant/irrelevant to refine the query vector.
