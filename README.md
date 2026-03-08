# RAG Document Q&A Demo

A locally-running Retrieval-Augmented Generation (RAG) system for document question answering.
Built as a learning project to demonstrate core RAG concepts: chunking, vector embeddings, retrieval, and constrained LLM prompting.

**Runs fully offline — no API keys, no external services, no data leaves your machine.**

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- llama3.2 model pulled: `ollama pull llama3.2`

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
pip install -r requirements.txt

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

### Embeddings & LLM
Both powered by **Ollama** running **llama3.2** locally.
No API keys. No data sent externally.

---

## Troubleshooting

**Ollama not running**
```bash
brew services start ollama
```

**Model not found**
```bash
ollama pull llama3.2
```

**Port already in use**
```bash
# Change port in app.py
app.run(debug=True, port=5001)
```

**Slow first response**
Normal - the model loads into memory on first query. Subsequent queries are faster.
