"""Text chunking strategies module."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List


def chunk_documents(
    documents: List[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[dict]:
    """Split documents into chunks using recursive character text splitting.

    Args:
        documents: List of document dicts with 'content' and 'metadata'.
        chunk_size: Maximum size of each chunk in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunk dicts with 'content' and 'metadata'.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in documents:
        texts = splitter.split_text(doc["content"])
        for i, text in enumerate(texts):
            chunks.append({
                "content": text,
                "metadata": {
                    **doc["metadata"],
                    "chunk_index": i,
                    "chunk_size_config": chunk_size,
                },
            })

    print(f"Created {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks
