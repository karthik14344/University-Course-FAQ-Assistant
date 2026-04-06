"""RAG Pipeline - combines all components into a unified system."""

import time
from groq import Groq
from typing import List

from config import (
    GROQ_API_KEY,
    KNOWLEDGE_BASE_DIR,
    VECTOR_STORE_DIR,
    CHUNK_CONFIGS,
    EMBEDDING_MODELS,
    LLM_CONFIGS,
    TOP_K,
)
from src.document_loader import load_and_preprocess
from src.chunking import chunk_documents
from src.embeddings import EmbeddingModel
from src.vector_store import ChromaVectorStore, FAISSVectorStore


SYSTEM_PROMPT = """You are a helpful university course assistant for the Department of Computer Science at NIT.
Answer the student's question based ONLY on the provided context.
If the context does not contain enough information to answer the question, say "I don't have enough information to answer that question based on the available documents."
Be concise, accurate, and helpful. Provide specific details like course codes, names, schedules, and contact information when available."""

RAG_PROMPT_TEMPLATE = """Context (retrieved from university knowledge base):
---
{context}
---

Student's Question: {question}

Answer:"""


def build_context(retrieved_docs: List[dict]) -> str:
    """Format retrieved documents into a context string."""
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = doc["metadata"].get("source", "unknown")
        score = doc.get("score", 0)
        context_parts.append(
            f"[Source: {source} | Relevance: {score:.3f}]\n{doc['content']}"
        )
    return "\n\n".join(context_parts)


def query_groq(prompt: str, system_prompt: str, model: str, temperature: float) -> str:
    """Query Groq API."""
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=1024,
    )
    return response.choices[0].message.content


def query_llm(prompt: str, system_prompt: str, llm_config: dict) -> str:
    """Route to the appropriate LLM provider."""
    model = llm_config["model"]
    temperature = llm_config.get("temperature", 0.3)
    return query_groq(prompt, system_prompt, model, temperature)


class RAGPipeline:
    """Complete RAG pipeline with configurable components."""

    def __init__(
        self,
        embedding_key: str = "minilm",
        chunk_key: str = "medium",
        vector_store_type: str = "chroma",
        llm_key: str = "groq_llama",
    ):
        self.embedding_key = embedding_key
        self.chunk_key = chunk_key
        self.vector_store_type = vector_store_type
        self.llm_key = llm_key
        self.llm_config = LLM_CONFIGS[llm_key]

        # Configuration details
        self.chunk_config = CHUNK_CONFIGS[chunk_key]
        self.embedding_config = EMBEDDING_MODELS[embedding_key]

        # Initialize embedding model
        self.embedding_model = EmbeddingModel(self.embedding_config["name"])

        # Initialize vector store
        store_name = f"{vector_store_type}_{embedding_key}_{chunk_key}"
        store_path = f"{VECTOR_STORE_DIR}/{store_name}"

        if vector_store_type == "chroma":
            self.vector_store = ChromaVectorStore(store_name, store_path)
        elif vector_store_type == "faiss":
            self.vector_store = FAISSVectorStore(store_path)
        else:
            raise ValueError(f"Unknown vector store type: {vector_store_type}")

        self.is_indexed = self.vector_store.count() > 0

    def index_documents(self):
        """Load, chunk, and index documents."""
        if self.is_indexed:
            print(f"Documents already indexed ({self.vector_store.count()} chunks). Skipping.")
            return

        # Load and preprocess
        documents = load_and_preprocess(KNOWLEDGE_BASE_DIR)

        # Chunk documents
        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_config["chunk_size"],
            chunk_overlap=self.chunk_config["chunk_overlap"],
        )

        # Index into vector store
        self.vector_store.add_documents(chunks, self.embedding_model)
        self.is_indexed = True

    def retrieve(self, query: str, top_k: int = None) -> List[dict]:
        """Retrieve relevant documents for a query."""
        if not self.is_indexed:
            raise RuntimeError("Documents not indexed yet. Call index_documents() first.")
        k = top_k or TOP_K
        return self.vector_store.query(query, self.embedding_model, top_k=k)

    def generate(self, query: str, top_k: int = None) -> dict:
        """Full RAG pipeline: retrieve + generate."""
        start_time = time.time()

        # Retrieve
        retrieved_docs = self.retrieve(query, top_k)
        retrieval_time = time.time() - start_time

        # Build prompt
        context = build_context(retrieved_docs)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)

        # Generate
        gen_start = time.time()
        answer = query_llm(prompt, SYSTEM_PROMPT, self.llm_config)
        generation_time = time.time() - gen_start

        total_time = time.time() - start_time

        return {
            "query": query,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "config": {
                "embedding": self.embedding_key,
                "chunk_size": self.chunk_key,
                "vector_store": self.vector_store_type,
                "llm": self.llm_key,
            },
            "timing": {
                "retrieval_time": round(retrieval_time, 3),
                "generation_time": round(generation_time, 3),
                "total_time": round(total_time, 3),
            },
        }

    def get_config_summary(self) -> str:
        """Return a human-readable configuration summary."""
        return (
            f"Embedding: {self.embedding_config['name']} ({self.embedding_config['dimensions']}d) | "
            f"Chunks: {self.chunk_config['chunk_size']} chars | "
            f"VectorDB: {self.vector_store_type} | "
            f"LLM: {self.llm_config['model']}"
        )
