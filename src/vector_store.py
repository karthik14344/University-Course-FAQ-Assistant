"""Vector database storage and retrieval module.

Supports two vector databases: ChromaDB and FAISS.
"""

import os
import numpy as np
import chromadb
import faiss
import json
from typing import List
from src.embeddings import EmbeddingModel


class ChromaVectorStore:
    """ChromaDB-based vector store."""

    def __init__(self, collection_name: str, persist_dir: str):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"ChromaDB collection '{collection_name}' ready (persist: {persist_dir})")

    def add_documents(self, chunks: List[dict], embedding_model: EmbeddingModel):
        """Add document chunks to the vector store."""
        texts = [chunk["content"] for chunk in chunks]
        embeddings = embedding_model.embed_texts(texts)
        ids = [f"doc_{i}" for i in range(len(chunks))]
        metadatas = [chunk["metadata"] for chunk in chunks]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )
        print(f"Added {len(chunks)} documents to ChromaDB")

    def query(self, query_text: str, embedding_model: EmbeddingModel, top_k: int = 5) -> List[dict]:
        """Retrieve top-k most similar documents."""
        query_embedding = embedding_model.embed_query(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i],  # cosine similarity
            })
        return retrieved

    def count(self) -> int:
        return self.collection.count()


class FAISSVectorStore:
    """FAISS-based vector store."""

    def __init__(self, persist_dir: str):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self.index = None
        self.documents = []
        self.metadatas = []
        print(f"FAISS vector store ready (persist: {persist_dir})")

    def add_documents(self, chunks: List[dict], embedding_model: EmbeddingModel):
        """Add document chunks to the FAISS index."""
        texts = [chunk["content"] for chunk in chunks]
        embeddings = embedding_model.embed_texts(texts)

        # Create FAISS index (L2 distance, then we normalize for cosine)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine sim

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        self.documents = texts
        self.metadatas = [chunk["metadata"] for chunk in chunks]

        # Persist to disk
        faiss.write_index(self.index, os.path.join(self.persist_dir, "index.faiss"))
        with open(os.path.join(self.persist_dir, "docs.json"), "w") as f:
            json.dump({"documents": self.documents, "metadatas": self.metadatas}, f)

        print(f"Added {len(chunks)} documents to FAISS index")

    def query(self, query_text: str, embedding_model: EmbeddingModel, top_k: int = 5) -> List[dict]:
        """Retrieve top-k most similar documents."""
        if self.index is None:
            # Try loading from disk
            index_path = os.path.join(self.persist_dir, "index.faiss")
            docs_path = os.path.join(self.persist_dir, "docs.json")
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)
                with open(docs_path, "r") as f:
                    data = json.load(f)
                    self.documents = data["documents"]
                    self.metadatas = data["metadatas"]
            else:
                return []

        query_embedding = embedding_model.embed_query(query_text).reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        retrieved = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            retrieved.append({
                "content": self.documents[idx],
                "metadata": self.metadatas[idx],
                "score": float(scores[0][i]),
            })
        return retrieved

    def count(self) -> int:
        return self.index.ntotal if self.index else 0
