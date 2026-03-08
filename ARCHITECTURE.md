# Architecture

## Overview

This is a locally-running Retrieval-Augmented Generation (RAG) system. It accepts PDF documents, processes them into searchable vector embeddings, and answers questions grounded only in the uploaded content.

All components run locally. No data leaves the machine.

---

## System Flow

```
PDF Upload
    │
    ▼
PyMuPDF (text extraction)
    │
    ▼
RecursiveCharacterTextSplitter (chunking)
    │
    ▼
HuggingFaceEmbeddings / all-MiniLM-L6-v2 (vectorize chunks)
    │
    ▼
FAISS Vector Store (index + store)
    │
    ▼
User Question
    │
    ▼
FAISS Similarity Search (retrieve top-k chunks)
    │
    ▼
Constrained Prompt + Retrieved Context
    │
    ▼
LlamaCpp / mistral-7b-instruct (generate answer)
    │
    ▼
Answer + Source Citations
```

---

## Components

### Document Ingestion (`rag.py → ingest_document`)

1. **PDF Parsing** - PyMuPDF loads the PDF and extracts raw text page by page
2. **Chunking** - Text is split using `RecursiveCharacterTextSplitter`:
   - `chunk_size=500` characters per chunk
   - `chunk_overlap=50` characters to preserve context at boundaries
   - Splits on natural boundaries: paragraphs → sentences → words → characters
3. **Embedding** - Each chunk is converted to a vector using `all-MiniLM-L6-v2` via sentence-transformers
4. **Storage** - Vectors are stored in a FAISS in-memory index

Multiple documents can be ingested, with chunks added to the same vector store and tagged with their source filename.

### Query Pipeline (`rag.py → query`)

1. The user's question is converted to a vector using the same embedding model
2. FAISS performs a similarity search and returns the top 4 most relevant chunks (`k=4`)
3. Those chunks are injected into a constrained prompt template
4. The LLM generates an answer using only the provided context
5. Source filenames are extracted from chunk metadata and returned alongside the answer

### Hallucination Prevention

The prompt explicitly instructs the model:
- Answer only from the provided context
- If the answer is not present, say so
- Do not fabricate information

This is enforced at the prompt level, not the model level.

### Web Layer (`app.py`)

A minimal Flask application with three endpoints:

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/upload` | Accept PDF, trigger ingestion, return chunk count |
| POST | `/ask` | Accept question, return answer and sources |
| POST | `/clear` | Reset the in-memory vector store |

---

## Technology Choices

### Why llama-cpp-python instead of Ollama?
Originally built with Ollama, but Ollama 0.17.7 has a Metal shader compilation bug on M5
(MTLGPUFamilyApple10) — the `OLLAMA_NO_METAL=1` flag is ignored in the new Go runner.
llama-cpp-python loads GGUF models directly with `n_gpu_layers=0` for true CPU-only
inference, no daemon required. The mistral GGUF blob from `ollama pull` is reused as-is.

### Why sentence-transformers for embeddings?
Dedicated embedding model (`all-MiniLM-L6-v2`) is faster and more accurate for semantic
search than using a general-purpose LLM for embeddings. Runs entirely in-process — no
external service or daemon needed.

### Why FAISS?
In-memory vector store with no external service dependency. Fast similarity search, zero
configuration. Trade-off: state is lost on restart. For production, swap for a persistent
store (pgvector, Pinecone, Weaviate). LangChain abstracts this as a one-line change.

### Why LangChain?
Provides `RetrievalQA`, document loaders, and text splitters out of the box. More
importantly, it decouples the orchestration logic from specific LLM or vector store
implementations — swapping Ollama for llama-cpp-python required minimal code changes.

### Why Flask?
Lightweight and sufficient for a local single-user tool. No need for async frameworks
at this scale.

---

## Limitations

- **In-memory only** - vector store resets on app restart; re-upload documents each session
- **No authentication** - local use only, not suitable for multi-user deployment as-is
- **Hardcoded model path** - `OLLAMA_MODEL_PATH` in `rag.py` points to a specific blob hash;
  needs updating if the model is re-pulled or changed
- **Fixed chunk size** - semantic chunking would produce better results for structured documents

---

## Local Development

```bash
# Activate virtual environment
source .rag-demo-venv/bin/activate

# Run the app (no Ollama daemon needed)
python app.py
```

App runs at: http://localhost:5000
