import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class RAGSystem:
    def __init__(self):
        self.vector_store = None
        self.embeddings = OllamaEmbeddings(model="llama3.2")
        self.llm = OllamaLLM(model="llama3.2", temperature=0)
        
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
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have enough information in the provided documents to answer that."
Do not make up any information.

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

    def clear(self):
        self.vector_store = None
