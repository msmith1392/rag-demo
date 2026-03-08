# RAG Document Q&A Demo

A locally-running Retrieval-Augmented Generation (RAG) system for document question answering.
Built as a learning project to demonstrate core RAG concepts: chunking, vector embeddings, retrieval, and constrained LLM prompting.

**Runs fully offline — no API keys, no external services, no data leaves your machine.**

---

## Prerequisites

- Python 3.10+
- The mistral GGUF model blob (see Setup below)

---

## Setup

```bash
# Clone the repo
git clone <repo-url>
cd rag-demo

# Create and activate virtual environment
python -m venv .rag-demo-venv
source .rag-demo-venv/bin/activate

# Install dependencies
# Note: llama-cpp-python must be compiled with Metal disabled on M5
CMAKE_ARGS="-DGGML_METAL=OFF" pip install llama-cpp-python --no-cache-dir
pip install -r requirements.txt

# Download the mistral model via Ollama (one-time)
ollama pull mistral
# Model blob will be at: ~/.ollama/models/blobs/

# Start the app
python app.py
```

Open your browser at: http://localhost:5000

---

## Project Structure

```
rag-demo/
├── app.py              # Flask web server and API routes
├── rag.py              # Core RAG logic (ingestion, embedding, retrieval)
├── requirements.txt    # Python dependencies
├── uploads/            # Uploaded PDFs (gitignored)
└── templates/
    └── index.html      # Single-page web UI
```

---

## Getting Started

1. Upload one or more PDF files using the web UI
2. Wait for ingestion to complete (chunks are embedded into FAISS)
3. Type a question and press Enter or click Ask
4. Answers are grounded only in your uploaded documents

---

## How It Works

### Chunking Strategy
Documents are split using **RecursiveCharacterTextSplitter** with:
- `chunk_size=500` characters per chunk
- `chunk_overlap=50` characters to preserve context at boundaries
- Splits on paragraphs → sentences → words → characters (in that order)

### Vector Store
**FAISS** (Facebook AI Similarity Search) stores document embeddings in-memory.
Chosen for simplicity — no external database required, fast local similarity search.

### Hallucination Prevention
The LLM prompt explicitly constrains the model:
> "Answer using ONLY the context below. If the answer is not in the context, say so."

This prevents the model from drawing on general training knowledge and keeps answers grounded in your documents.

### Embeddings
**sentence-transformers** (`all-MiniLM-L6-v2`) runs locally via HuggingFace — fast, lightweight, no external calls.

### LLM
**llama-cpp-python** loads the mistral GGUF model directly with `n_gpu_layers=0` (CPU-only).
No Ollama daemon required at runtime. No API keys. No data sent externally.

---

## Troubleshooting

**M5 Mac — Metal GPU error**
Ollama 0.17.7 has a Metal shader compilation bug on M5 (MTLGPUFamilyApple10).
This project bypasses Ollama entirely using llama-cpp-python compiled without Metal:
```bash
CMAKE_ARGS="-DGGML_METAL=OFF" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

**Model blob not found**
Update `OLLAMA_MODEL_PATH` in `rag.py` to match your local blob hash:
```bash
ls ~/.ollama/models/blobs/
```

**Port already in use**
```bash
# Change port in app.py
app.run(debug=True, port=5001)
```

**Slow first response**
Normal — the model loads into memory on first query. Subsequent queries are faster.
