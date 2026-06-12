"""
PDF loading and text chunking utilities for the HR Policy Assistant.

This module handles:
  1. Loading PDF files page by page via LangChain's PyPDFLoader
  2. Enriching each page with source and page-number metadata
  3. Splitting page text into smaller chunks for vector embedding
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default chunking parameters used across the ingestion pipeline
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100


def load_pdf_pages(pdf_path: str | Path) -> list[Document]:
    """
    Load a PDF file and return one LangChain Document per page.

    PyPDFLoader reads the file sequentially and extracts text from each page
    individually, which preserves page boundaries before chunking.

    Args:
        pdf_path: Path to the PDF file on disk.

    Returns:
        A list of Document objects, one per page, with raw page text and
        loader-provided metadata (source path, page index).
    """
    pdf_path = Path(pdf_path)

    # Step 1: Initialize LangChain's PyPDFLoader with the target file path
    loader = PyPDFLoader(str(pdf_path))

    # Step 2: Load all pages — each call to load() returns one Document per page
    pages = loader.load()

    return pages


def enrich_page_metadata(
    pages: list[Document],
    pdf_path: str | Path,
) -> list[Document]:
    """
    Attach consistent metadata to every page document.

    Ensures each chunk later inherits:
      - source: the PDF filename (e.g. "HR_Policy.pdf")
      - page:   the 1-based page number for human-readable citations

    Args:
        pages:    Documents returned by load_pdf_pages().
        pdf_path: Original PDF path used to derive the document name.

    Returns:
        The same list of Documents with normalized metadata applied.
    """
    pdf_path = Path(pdf_path)
    source_name = pdf_path.name  # e.g. "HR_Policy.pdf"

    enriched_pages: list[Document] = []

    for page_doc in pages:
        # PyPDFLoader stores a 0-based page index; convert to 1-based for display
        raw_page = page_doc.metadata.get("page", 0)
        page_number = int(raw_page) + 1

        # Step 3: Build a clean metadata dict that will propagate to every chunk
        metadata = {
            **page_doc.metadata,
            "source": source_name,
            "page": page_number,
        }

        enriched_pages.append(
            Document(page_content=page_doc.page_content, metadata=metadata)
        )

    return enriched_pages


def split_into_chunks(
    pages: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split page documents into smaller overlapping text chunks.

    RecursiveCharacterTextSplitter tries to break on natural boundaries
    (paragraphs, sentences, words) before hard-cutting at chunk_size,
    which keeps semantic units intact for better retrieval.

    Args:
        pages:          Enriched page Documents from enrich_page_metadata().
        chunk_size:     Maximum characters per chunk (default: 500).
        chunk_overlap:  Characters shared between adjacent chunks (default: 100).

    Returns:
        A flat list of chunk Documents, each carrying the source/page metadata
        of the page it was split from.
    """
    # Step 4: Configure the text splitter with the required size and overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        # Prefer splitting on paragraph/sentence boundaries when possible
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Step 5: Split all pages; metadata (source, page) is copied to each chunk
    chunks = text_splitter.split_documents(pages)

    return chunks


def process_pdf(
    pdf_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    End-to-end PDF processing: load pages, enrich metadata, and chunk text.

    This is the main entry point used by ingest.py. It chains the three
    reusable steps above into a single call.

    Args:
        pdf_path:       Path to the HR policy PDF.
        chunk_size:     Maximum characters per chunk.
        chunk_overlap:  Overlap between consecutive chunks.

    Returns:
        Ready-to-embed Document chunks with source and page metadata attached.
    """
    pdf_path = Path(pdf_path)

    # Step A: Extract text page by page from the PDF
    pages = load_pdf_pages(pdf_path)

    # Step B: Normalize metadata so every chunk knows its source and page
    enriched_pages = enrich_page_metadata(pages, pdf_path)

    # Step C: Split pages into retrieval-sized chunks
    chunks = split_into_chunks(
        enriched_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return chunks
