"""
Embedding, FAISS, and retrieval utilities for the HR Policy Assistant.

How semantic search works
-------------------------
Traditional keyword search looks for exact word matches. Semantic search
understands *meaning*:

  1. EMBED AT INGESTION TIME
     Each HR policy chunk is passed through the all-MiniLM-L6-v2 model,
     which converts the text into a 384-dimensional vector (a list of
     numbers). Chunks with similar meaning end up with vectors that are
     close together in mathematical space.

  2. EMBED AT QUERY TIME
     When a user asks "How many vacation days do I get?", the same model
     converts that question into a vector using the identical process.

  3. SIMILARITY SEARCH IN FAISS
     FAISS compares the query vector against every stored chunk vector and
     finds the k nearest neighbours (smallest cosine distance). Those
     nearest chunks are the most semantically relevant policy sections,
     even if they do not share the exact words in the question.

  4. RETURN TO THE LLM
     The retrieved chunks (with page numbers and source filenames) are
     passed as context to Gemini so the answer is grounded in the policy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_FILE = "index.faiss"
FAISS_DOCSTORE_FILE = "index.pkl"

# Retrieval defaults — similarity search returns the k closest vectors
DEFAULT_SEARCH_TYPE = "similarity"
DEFAULT_TOP_K = 3

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class VectorStoreError(Exception):
    """Base exception for all vector store operations."""


class EmbeddingError(VectorStoreError):
    """Raised when the embedding model fails to load or encode text."""


class IndexBuildError(VectorStoreError):
    """Raised when the FAISS index cannot be created."""


class IndexSaveError(VectorStoreError):
    """Raised when the FAISS index cannot be saved to disk."""


class IndexLoadError(VectorStoreError):
    """Raised when a saved FAISS index cannot be loaded."""


class RetrievalError(VectorStoreError):
    """Raised when semantic search / document retrieval fails."""


# ---------------------------------------------------------------------------
# Retrieval result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RetrievedChunk:
    """
    A single policy chunk returned by semantic search.

    Attributes:
        content: The text of the matched policy section.
        page:    1-based page number in the source PDF (if available).
        source:  Source document filename (e.g. "HR_Policy.pdf").
    """

    content: str
    page: int | None
    source: str | None


@dataclass(frozen=True)
class RetrievalResult:
    """
    Structured output from a user query.

    Attributes:
        query:  The original user question.
        chunks: Top-k semantically similar policy chunks, ranked by relevance.
    """

    query: str
    chunks: list[RetrievedChunk]


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Load the Sentence Transformers embedding model (all-MiniLM-L6-v2).

    The same model must be used during ingestion and retrieval so that
    query vectors and document vectors live in the same semantic space.

    Returns:
        A HuggingFaceEmbeddings instance ready to encode text.

    Raises:
        EmbeddingError: If the model cannot be downloaded or initialized.
    """
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load embedding model '{EMBEDDING_MODEL}'. "
            "Ensure sentence-transformers is installed and you have internet "
            "access for the first download."
        ) from exc


# ---------------------------------------------------------------------------
# Embedding generation (used during ingestion)
# ---------------------------------------------------------------------------

def _validate_chunks(chunks: list[Document]) -> None:
    """Raise ValueError if the chunk list is empty or has no readable text."""
    if not chunks:
        raise ValueError(
            "No text chunks provided. The PDF may be empty or could not be parsed."
        )

    non_empty = [c for c in chunks if c.page_content and c.page_content.strip()]
    if not non_empty:
        raise ValueError(
            "All chunks are empty. Check that the PDF contains selectable text."
        )


def generate_chunk_embeddings(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings | None = None,
) -> tuple[list[str], list[list[float]]]:
    """
    Generate embedding vectors for every text chunk.

    Args:
        chunks:     Document chunks produced by the PDF loader.
        embeddings: Optional pre-loaded model; loads a new one if omitted.

    Returns:
        Tuple of (texts, vectors) — one vector per chunk.

    Raises:
        ValueError:     If chunks are empty or contain no text.
        EmbeddingError: If vector generation fails.
    """
    _validate_chunks(chunks)

    valid_chunks = [c for c in chunks if c.page_content and c.page_content.strip()]
    texts = [chunk.page_content for chunk in valid_chunks]

    if embeddings is None:
        embeddings = get_embeddings()

    try:
        vectors = embeddings.embed_documents(texts)
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to generate embeddings for {len(texts)} chunk(s)."
        ) from exc

    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}."
        )

    logger.info("Generated embeddings for %d chunk(s)", len(texts))
    return texts, vectors


# ---------------------------------------------------------------------------
# FAISS index — build, save, load
# ---------------------------------------------------------------------------

def create_faiss_index(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Build a FAISS vector index from document chunks.

    Raises:
        IndexBuildError: If index creation fails.
    """
    _validate_chunks(chunks)

    if embeddings is None:
        embeddings = get_embeddings()

    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    except VectorStoreError:
        raise
    except Exception as exc:
        raise IndexBuildError(
            "Failed to build FAISS index from document chunks."
        ) from exc

    logger.info("FAISS index created with %d document(s)", len(chunks))
    return vectorstore


def save_faiss_index(vectorstore: FAISS, persist_dir: str | Path) -> Path:
    """
    Save the FAISS index to disk (index.faiss + index.pkl).

    Raises:
        IndexSaveError: If the directory cannot be written or files are missing.
    """
    persist_dir = Path(persist_dir)

    try:
        persist_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(persist_dir))
    except OSError as exc:
        raise IndexSaveError(
            f"Cannot write FAISS index to '{persist_dir}'. "
            "Check folder permissions."
        ) from exc
    except Exception as exc:
        raise IndexSaveError(
            f"Unexpected error while saving FAISS index to '{persist_dir}'."
        ) from exc

    index_file = persist_dir / FAISS_INDEX_FILE
    docstore_file = persist_dir / FAISS_DOCSTORE_FILE

    if not index_file.exists() or not docstore_file.exists():
        raise IndexSaveError(
            f"FAISS save appeared to succeed but expected files are missing in "
            f"'{persist_dir}'. Look for {FAISS_INDEX_FILE} and {FAISS_DOCSTORE_FILE}."
        )

    logger.info("FAISS index saved to %s", persist_dir)
    return persist_dir.resolve()


def vectorstore_exists(persist_dir: str | Path) -> bool:
    """Return True if both FAISS index files exist on disk."""
    persist_dir = Path(persist_dir)
    return (
        (persist_dir / FAISS_INDEX_FILE).is_file()
        and (persist_dir / FAISS_DOCSTORE_FILE).is_file()
    )


def build_vectorstore(
    chunks: list[Document],
    persist_dir: str | Path,
) -> FAISS:
    """
    End-to-end ingestion helper: embed chunks, build FAISS, and save locally.

    Raises:
        VectorStoreError: On any embedding, build, or save failure.
    """
    embeddings = get_embeddings()
    generate_chunk_embeddings(chunks, embeddings)
    vectorstore = create_faiss_index(chunks, embeddings)
    save_faiss_index(vectorstore, persist_dir)
    return vectorstore


def load_vectorstore(
    persist_dir: str | Path,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Load a previously saved FAISS index from vectorstore/.

    Step 1 of the retrieval layer: reads index.faiss and index.pkl from disk
    and pairs them with the embedding model so queries can be encoded.

    Args:
        persist_dir: Directory containing the saved FAISS index.
        embeddings:  Optional pre-loaded model; loads a new one if omitted.

    Returns:
        A FAISS vector store ready for similarity search.

    Raises:
        IndexLoadError: If index files are missing or corrupt.
        EmbeddingError: If the embedding model cannot be loaded.
    """
    persist_dir = Path(persist_dir)

    if not vectorstore_exists(persist_dir):
        raise IndexLoadError(
            f"No FAISS index found in '{persist_dir}'. "
            "Run 'python ingest.py' to build the index first."
        )

    try:
        if embeddings is None:
            embeddings = get_embeddings()

        vectorstore = FAISS.load_local(
            str(persist_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except (IndexLoadError, EmbeddingError):
        raise
    except Exception as exc:
        raise IndexLoadError(
            f"Failed to load FAISS index from '{persist_dir}'. "
            "The index may be corrupt — try re-running ingest.py."
        ) from exc

    logger.info("FAISS index loaded from %s", persist_dir)
    return vectorstore


# ---------------------------------------------------------------------------
# Retrieval layer
# ---------------------------------------------------------------------------

def _validate_query(query: str) -> str:
    """
    Validate and normalise a user query before semantic search.

    Raises:
        ValueError: If the query is empty or whitespace-only.
    """
    if query is None:
        raise ValueError("Query cannot be None.")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty.")

    return cleaned


def _documents_to_chunks(documents: list[Document]) -> list[RetrievedChunk]:
    """
    Convert LangChain Document objects into structured RetrievedChunk results.

    Extracts page number and source filename from each document's metadata
    so callers receive citation-ready information alongside the text.
    """
    results: list[RetrievedChunk] = []

    for doc in documents:
        metadata = doc.metadata or {}
        page = metadata.get("page")
        source = metadata.get("source")

        results.append(
            RetrievedChunk(
                content=doc.page_content,
                page=int(page) if page is not None else None,
                source=str(source) if source is not None else None,
            )
        )

    return results


def get_retriever(
    vectorstore: FAISS,
    k: int = DEFAULT_TOP_K,
    search_type: str = DEFAULT_SEARCH_TYPE,
):
    """
    Create a LangChain retriever configured for similarity search.

    Step 3 of the retrieval layer: wraps the FAISS index in a retriever
    that finds the k chunk vectors closest to any query vector.

    Args:
        vectorstore:  A loaded FAISS index.
        k:            Number of top matches to return (default: 3).
        search_type:  Search strategy — "similarity" ranks by vector distance.

    Returns:
        A LangChain retriever used by HRPolicyRetriever and chatbot.py.

    Raises:
        ValueError: If k is less than 1 or search_type is empty.
    """
    if k < 1:
        raise ValueError("k must be at least 1.")

    if not search_type:
        raise ValueError("search_type cannot be empty.")

    return vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )


def retrieve_documents(
    query: str,
    vectorstore: FAISS,
    k: int = DEFAULT_TOP_K,
    search_type: str = DEFAULT_SEARCH_TYPE,
) -> RetrievalResult:
    """
    Run semantic search for a user query and return structured results.

    This is the core retrieval function:
      1. Validate the query string
      2. Embed the query with all-MiniLM-L6-v2 (handled inside the retriever)
      3. Find the k most similar chunk vectors in FAISS
      4. Return chunk text, page numbers, and source document names

    Args:
        query:        User question in natural language.
        vectorstore:  Loaded FAISS index.
        k:            Number of chunks to retrieve.
        search_type:  FAISS search strategy (default: "similarity").

    Returns:
        RetrievalResult with ranked chunks and citation metadata.

    Raises:
        ValueError:       If the query is invalid.
        RetrievalError:   If the search operation fails.
    """
    cleaned_query = _validate_query(query)
    retriever = get_retriever(vectorstore, k=k, search_type=search_type)

    try:
        # The retriever embeds the query, searches FAISS, and returns Documents
        documents: list[Document] = retriever.invoke(cleaned_query)
    except Exception as exc:
        raise RetrievalError(
            f"Semantic search failed for query: '{cleaned_query[:80]}'"
        ) from exc

    chunks = _documents_to_chunks(documents)
    logger.info(
        "Retrieved %d chunk(s) for query: '%s'", len(chunks), cleaned_query[:60]
    )

    return RetrievalResult(query=cleaned_query, chunks=chunks)


class HRPolicyRetriever:
    """
    High-level retrieval layer for the HR Policy Assistant.

    Loads the FAISS index and embedding model once, then serves repeated
    semantic search queries with structured, citation-ready results.

    Usage:
        retriever = HRPolicyRetriever("vectorstore/")
        result = retriever.retrieve("How many leave days do I get?")
        for chunk in result.chunks:
            print(chunk.source, chunk.page, chunk.content)
    """

    def __init__(
        self,
        persist_dir: str | Path,
        k: int = DEFAULT_TOP_K,
        search_type: str = DEFAULT_SEARCH_TYPE,
    ):
        """
        Initialise the retrieval layer.

        Steps performed on construction:
          1. Load the embedding model (all-MiniLM-L6-v2)
          2. Load the FAISS index from vectorstore/
          3. Create a similarity retriever with the configured k value

        Args:
            persist_dir:  Path to the saved FAISS index directory.
            k:            Number of chunks to retrieve per query.
            search_type:  FAISS search strategy.

        Raises:
            IndexLoadError:  If the FAISS index is missing or corrupt.
            EmbeddingError:  If the embedding model cannot be loaded.
            ValueError:      If k or search_type are invalid.
        """
        self.persist_dir = Path(persist_dir)
        self.k = k
        self.search_type = search_type

        # Step 1: Load the same embedding model used during ingestion
        self.embeddings = get_embeddings()

        # Step 2: Load the FAISS index from disk
        self.vectorstore = load_vectorstore(self.persist_dir, self.embeddings)

        # Step 3: Create a similarity retriever (top-k nearest vectors)
        self.retriever = get_retriever(
            self.vectorstore,
            k=self.k,
            search_type=self.search_type,
        )

        logger.info(
            "HRPolicyRetriever ready — search_type=%s, k=%d, index=%s",
            self.search_type,
            self.k,
            self.persist_dir,
        )

    def retrieve(self, query: str) -> RetrievalResult:
        """
        Accept a user query and return the most relevant policy chunks.

        Args:
            query: Natural-language HR policy question.

        Returns:
            RetrievalResult containing:
              - chunks:  list of RetrievedChunk (text + page + source)
              - query:   the normalised input question

        Raises:
            ValueError:     If the query is empty.
            RetrievalError: If semantic search fails.
        """
        return retrieve_documents(
            query=query,
            vectorstore=self.vectorstore,
            k=self.k,
            search_type=self.search_type,
        )
