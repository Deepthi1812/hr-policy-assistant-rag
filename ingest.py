"""
Ingestion pipeline: PDF → text chunks → embeddings → FAISS vector store.

Run this script once (or whenever the HR policy PDF is updated) to build
the searchable index used by the chatbot at query time.

Usage:
    python ingest.py
"""

import logging
import sys
from pathlib import Path

from utils.pdf_loader import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    enrich_page_metadata,
    load_pdf_pages,
    split_into_chunks,
)
from utils.retriever import (
    EmbeddingError,
    IndexBuildError,
    IndexSaveError,
    VectorStoreError,
    build_vectorstore,
    vectorstore_exists,
)

# ---------------------------------------------------------------------------
# Paths — resolved relative to this file so the script works from any cwd
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "HR_Policy.pdf"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list:
    """
    Load a PDF and split it into metadata-rich text chunks.

    Steps:
      1. Read the PDF page by page (PyPDFLoader)
      2. Attach source filename and page number to each page
      3. Split pages into overlapping chunks for embedding

    Args:
        pdf_path:      Path to the HR policy PDF.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        List of LangChain Document chunks ready for embedding.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError:        If the PDF yields no usable text.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at '{pdf_path}'. "
            "Place HR_Policy.pdf in the data/ folder and try again."
        )

    if not pdf_path.is_file():
        raise ValueError(f"Expected a PDF file but found: '{pdf_path}'")

    # --- Load pages ---
    try:
        pages = load_pdf_pages(pdf_path)
    except Exception as exc:
        raise ValueError(
            f"Failed to read PDF '{pdf_path.name}'. "
            "Ensure the file is a valid, non-corrupt PDF."
        ) from exc

    if not pages:
        raise ValueError(
            f"PDF '{pdf_path.name}' contains no pages. "
            "Check that the document is not empty."
        )

    # --- Enrich metadata ---
    enriched_pages = enrich_page_metadata(pages, pdf_path)

    # --- Split into chunks ---
    chunks = split_into_chunks(
        enriched_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise ValueError(
            f"PDF '{pdf_path.name}' produced no text chunks. "
            "The document may contain only images (scanned PDFs need OCR)."
        )

    return chunks


def embed_and_store(
    chunks: list,
    persist_dir: Path = VECTORSTORE_DIR,
) -> Path:
    """
    Embed all chunks and save the FAISS index to vectorstore/.

    Uses the all-MiniLM-L6-v2 Sentence Transformers model to convert
    each chunk into a vector, then stores all vectors in a FAISS index.

    Args:
        chunks:      Text chunks from load_and_chunk_pdf().
        persist_dir: Directory where index.faiss and index.pkl are saved.

    Returns:
        Resolved path to the saved vector store directory.

    Raises:
        VectorStoreError: If embedding or index persistence fails.
    """
    try:
        build_vectorstore(chunks, persist_dir)
    except (EmbeddingError, IndexBuildError, IndexSaveError) as exc:
        # Re-raise with context — caller handles user-facing messages
        raise VectorStoreError(
            f"Vector store build failed: {exc}"
        ) from exc

    if not vectorstore_exists(persist_dir):
        raise VectorStoreError(
            f"Ingestion finished but index files are missing in '{persist_dir}'."
        )

    return persist_dir.resolve()


def ingest(
    pdf_path: Path = PDF_PATH,
    persist_dir: Path = VECTORSTORE_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """
    Run the full ingestion pipeline end to end.

    Pipeline:
      [1/6] Validate PDF path
      [2/6] Load PDF pages
      [3/6] Enrich metadata
      [4/6] Split into chunks
      [5/6] Generate embeddings (all-MiniLM-L6-v2)
      [6/6] Build and save FAISS index to vectorstore/

    Args:
        pdf_path:      Path to the HR policy PDF.
        persist_dir:   Output directory for the FAISS index.
        chunk_size:    Max characters per text chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Number of chunks indexed.

    Raises:
        FileNotFoundError: PDF missing.
        ValueError:        PDF empty or unreadable.
        VectorStoreError:  Embedding or FAISS save failed.
    """
    print(f"[1/6] Source PDF : {pdf_path.name}")
    print(f"      Output dir : {persist_dir}")
    print(f"      Chunk size : {chunk_size} chars | Overlap: {chunk_overlap} chars")

    # Steps 2–4: load, enrich metadata, and chunk the PDF
    print("[2/6] Loading PDF pages...")
    print("[3/6] Enriching metadata (source, page number)...")
    print("[4/6] Splitting text into chunks...")
    chunks = load_and_chunk_pdf(
        pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    print(f"      Created {len(chunks)} chunk(s)")

    if chunks:
        sample = chunks[0].metadata
        print(
            f"      Sample metadata: "
            f"source={sample.get('source')}, page={sample.get('page')}"
        )

    # Steps 5–6: embed chunks and persist FAISS index
    print("[5/6] Generating embeddings with all-MiniLM-L6-v2...")
    print("[6/6] Building and saving FAISS index...")
    saved_path = embed_and_store(chunks, persist_dir)
    print(f"      Vector store saved to {saved_path}")

    return len(chunks)


def main() -> int:
    """
    CLI entry point with top-level error handling.

    Returns:
        Exit code 0 on success, 1 on failure.
    """
    try:
        total_chunks = ingest()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except ValueError as exc:
        logger.error("PDF processing error: %s", exc)
        return 1
    except VectorStoreError as exc:
        logger.error("Vector store error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Ingestion cancelled by user.")
        return 1
    except Exception as exc:
        logger.error("Unexpected error during ingestion: %s", exc)
        return 1

    print(f"\nIngestion complete — {total_chunks} chunk(s) indexed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
