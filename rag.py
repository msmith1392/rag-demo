import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")


class RAGSystem:
    def __init__(self):
        self.vector_store = None

        # Use local sentence-transformers for embeddings — no Ollama needed
        # all-MiniLM-L6-v2: fast, lightweight, great for semantic search
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )

        # Ollama: serves the mistral model via local API
        # Running inside the same container, so host is localhost
        self.llm = Ollama(
            base_url=OLLAMA_HOST,
            model=OLLAMA_MODEL,
            temperature=0.1,
        )

        # Chunking strategy: recursive character splitting
        # Tries to split on paragraphs, then sentences, then words
        # chunk_size=500: each chunk is ~500 characters
        # chunk_overlap=50: chunks overlap by 50 chars to preserve context at boundaries
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        # Hallucination prevention: constrained prompt
        # Explicitly tells the LLM to only use provided context
        # Prompt is model-agnostic — no model-specific tags
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a precise document analyst. Use ONLY the context below to answer the question.
If the answer cannot be found in the context, say exactly: "I don't have enough information in the provided documents to answer that."
Never fabricate information. Be specific and thorough in your answer.

Context:
{context}

Question: {question}

Answer:"""
        )

    def ingest_document(self, filepath: str, filename: str) -> int:
        # Load PDF and extract text
        loader = PyMuPDFLoader(filepath)
        documents = loader.load()

        # Split into chunks
        chunks = self.text_splitter.split_documents(documents)

        # Tag each chunk with source filename for citation
        for chunk in chunks:
            chunk.metadata['source'] = filename

        # Create or update vector store with embeddings
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)

        return len(chunks)

    def query(self, question: str):
        # Retrieve top 4 most relevant chunks
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )

        result = qa_chain.invoke({"query": question})
        answer = result["result"]

        # Extract unique source filenames for citation
        sources = list(set(
            doc.metadata.get('source', 'unknown')
            for doc in result["source_documents"]
        ))

        return answer, sources

    def has_documents(self) -> bool:
        return self.vector_store is not None

    def is_model_loaded(self) -> bool:
        return self.llm is not None

    def clear(self):
        self.vector_store = None
