"""Embedding generation module using HuggingFace models."""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List


class EmbeddingModel:
    """Wrapper for sentence-transformer embedding models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.dimensions = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimensions: {self.dimensions}")

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        embedding = self.model.encode([query], show_progress_bar=False)
        return np.array(embedding[0], dtype=np.float32)
