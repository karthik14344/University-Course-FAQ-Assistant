"""Document ingestion and preprocessing module."""

import os
import re
from typing import List


def load_documents(knowledge_base_dir: str) -> List[dict]:
    """Load all text documents from the knowledge base directory.

    Returns a list of dicts with 'content' and 'metadata' keys.
    """
    documents = []
    for filename in sorted(os.listdir(knowledge_base_dir)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(knowledge_base_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append({
            "content": content,
            "metadata": {
                "source": filename,
                "filepath": filepath,
            },
        })
    return documents


def preprocess_text(text: str) -> str:
    """Clean and normalize text content."""
    # Normalize whitespace (collapse multiple spaces/newlines but keep structure)
    text = re.sub(r"[ \t]+", " ", text)
    # Remove excessive blank lines (keep max 2 newlines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def load_and_preprocess(knowledge_base_dir: str) -> List[dict]:
    """Load documents and apply preprocessing."""
    documents = load_documents(knowledge_base_dir)
    for doc in documents:
        doc["content"] = preprocess_text(doc["content"])
    print(f"Loaded {len(documents)} documents from {knowledge_base_dir}")
    return documents
