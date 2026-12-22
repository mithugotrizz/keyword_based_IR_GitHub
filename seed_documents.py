"""
Sample Document Generator and Seeder for Smart Document Search.
Generates realistic educational PDF and TXT documents and indexes them in SQLite.
Run manually:
    python seed_documents.py
"""

import os
import sys
import json
import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from database.db import init_db, add_document, add_document_chunks, get_documents_count, DEFAULT_DB_PATH
from search.extractor import extract_document_text
from search.chunking import chunk_document

UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)


def create_sample_pdf_os(file_path: str):
    """Create a 2-page educational PDF on Operating Systems."""
    doc = pymupdf.open()

    # Page 1: Processes and Scheduling
    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        "Operating System Architecture - Page 1\n\n"
        "An operating system (OS) manages computer hardware resources and executes applications. "
        "The kernel serves as the central core of an operating system, handling process scheduling, "
        "inter-process communication, and hardware interrupts. CPU scheduling algorithms like Round Robin "
        "and Priority Scheduling ensure equitable processor sharing among multiple active processes."
    )

    # Page 2: Virtual Memory and Paging
    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "Operating System Memory Management - Page 2\n\n"
        "Virtual memory allows an operating system to execute processes that exceed physical RAM size. "
        "Through paging and segmentation, the operating system translates logical memory addresses into physical "
        "frames. Page replacement algorithms such as LRU (Least Recently Used) and FIFO resolve page faults "
        "and maintain system stability while avoiding thrashing and deadlock conditions."
    )

    doc.save(file_path)
    doc.close()


def create_sample_pdf_networks(file_path: str):
    """Create a 2-page educational PDF on Computer Networks."""
    doc = pymupdf.open()

    # Page 1: Network Layers
    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        "Computer Networks Architecture - Page 1\n\n"
        "Computer networks enable distributed computing devices to communicate over physical and wireless media. "
        "The standard TCP/IP network protocol stack divides networking into application, transport, internet, "
        "and link layers. The transport layer relies on TCP for reliable data packet transmission and UDP for fast, "
        "connectionless packet streaming across routers."
    )

    # Page 2: Routing and DNS
    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "Routing Protocols and DNS - Page 2\n\n"
        "Routing algorithms determine the optimal transmission paths for packets across interconnected network routers. "
        "IP addressing uniquely identifies every host on the global internet. The Domain Name System (DNS) "
        "translates human-readable domain names into numerical IP addresses, facilitating seamless web navigation."
    )

    doc.save(file_path)
    doc.close()


def create_sample_txt_dbms(file_path: str):
    """Create an educational TXT document on Database Management Systems."""
    content = (
        "Database Management System (DBMS) Fundamentals\n\n"
        "A Database Management System (DBMS) is software that manages structured data collections. "
        "Relational database systems organize data into structured tables linked by primary and foreign keys. "
        "SQL (Structured Query Language) enables complex database querying, data manipulation, and schema definition.\n\n"
        "Key database concepts include ACID properties (Atomicity, Consistency, Isolation, Durability) which guarantee "
        "reliable transaction processing. Database indexing with B-Trees and Hash indexes significantly accelerates "
        "query execution and database record retrieval."
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)


def create_sample_txt_ir(file_path: str):
    """Create an educational TXT document on Information Retrieval."""
    content = (
        "Information Retrieval and Inverted Indexing\n\n"
        "Information retrieval (IR) focuses on finding unstructured documents matching keyword queries from large collections. "
        "Unlike a relational database that executes exact SQL queries, an information retrieval system evaluates "
        "document relevance using statistical term frequency.\n\n"
        "Key components of an information retrieval pipeline include tokenization, stopword removal, and the inverted index. "
        "An inverted index maps terms to document postings, allowing rapid keyword lookup and relevance score ranking."
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)


def seed_sample_documents(db_path: str = None) -> int:
    """Generate and insert sample documents into the repository."""
    init_db(db_path)

    sample_specs = [
        ("Operating_System_Notes.pdf", "pdf", create_sample_pdf_os),
        ("Computer_Networks_Guide.pdf", "pdf", create_sample_pdf_networks),
        ("DBMS_Fundamentals.txt", "txt", create_sample_txt_dbms),
        ("Information_Retrieval_Concepts.txt", "txt", create_sample_txt_ir),
    ]

    added = 0
    for orig_name, file_type, creator in sample_specs:
        if get_documents_count(db_path) >= 5:
            break

        stored_filename = f"sample_{orig_name}"
        file_path = os.path.join(UPLOADS_DIR, stored_filename)
        creator(file_path)

        file_size = os.path.getsize(file_path)
        full_text, pages_data = extract_document_text(file_path, file_type)
        pages_json = json.dumps(pages_data) if pages_data else ""

        new_id = add_document(
            filename=stored_filename,
            original_filename=orig_name,
            file_type=file_type,
            file_size=file_size,
            extracted_text=full_text,
            pages_json=pages_json,
            db_path=db_path
        )
        chunks = chunk_document(
            extracted_text=full_text,
            pages_data=pages_data,
            file_type=file_type,
            doc_id=new_id
        )
        if chunks:
            add_document_chunks(new_id, chunks, db_path=db_path)
        added += 1

    return added


if __name__ == "__main__":
    print("Seeding sample documents...")
    init_db()
    count = seed_sample_documents()
    print(f"Added {count} sample documents. Total in database: {get_documents_count()}")
