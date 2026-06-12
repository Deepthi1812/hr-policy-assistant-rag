# System Architecture

## Workflow

PDF Document
↓
Text Extraction
↓
Chunking
↓
Embedding Generation
↓
FAISS Vector Store
↓
Retriever
↓
Gemini LLM
↓
Answer + Source Citation

---

## Components

### PDF Loader
Extracts text and metadata from HR policy documents.

### Text Splitter
Splits large documents into smaller chunks.

- Chunk Size: 500
- Chunk Overlap: 100

### Embedding Model
all-MiniLM-L6-v2 converts text into vector embeddings.

### FAISS
Stores embeddings and performs similarity search.

### Retriever
Finds relevant chunks for a user query.

### Gemini LLM
Generates answers using retrieved context.

### Streamlit UI
Provides a conversational interface.

### Source Attribution
Displays document name and page number used to generate answers.