import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Paths ---
KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "vector_stores")

# --- Chunking Configurations ---
CHUNK_CONFIGS = {
    "small": {"chunk_size": 200, "chunk_overlap": 50},
    "medium": {"chunk_size": 500, "chunk_overlap": 100},
    "large": {"chunk_size": 1000, "chunk_overlap": 200},
}

# --- Embedding Models (HuggingFace sentence-transformers) ---
EMBEDDING_MODELS = {
    "minilm": {
        "name": "all-MiniLM-L6-v2",
        "dimensions": 384,
    },
    "bge-small": {
        "name": "BAAI/bge-small-en-v1.5",
        "dimensions": 384,
    },
}

# --- LLM Configurations ---
LLM_CONFIGS = {
    "groq_llama": {
        "provider": "groq",
        "model": "llama-3.1-8b-instant",
        "temperature": 0.3,
    },
    "groq_qwen": {
        "provider": "groq",
        "model": "qwen/qwen3-32b",
        "temperature": 0.3,
    },
}

# --- Retrieval ---
TOP_K = 5  # Number of documents to retrieve
