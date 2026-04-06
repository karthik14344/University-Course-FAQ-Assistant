"""
University Course FAQ Assistant - RAG System
Interactive demo for querying the university knowledge base.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from src.rag_pipeline import RAGPipeline


def print_separator():
    print("=" * 70)


def print_result(result: dict):
    """Pretty print the RAG result."""
    print_separator()
    print(f"\nQuestion: {result['query']}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\n--- Retrieved {len(result['retrieved_docs'])} documents ---")
    for i, doc in enumerate(result["retrieved_docs"], 1):
        source = doc["metadata"].get("source", "unknown")
        score = doc.get("score", 0)
        preview = doc["content"][:100].replace("\n", " ")
        print(f"  [{i}] {source} (score: {score:.3f}) - {preview}...")
    print(f"\nTiming: retrieval={result['timing']['retrieval_time']}s, "
          f"generation={result['timing']['generation_time']}s, "
          f"total={result['timing']['total_time']}s")
    print_separator()


def interactive_mode():
    """Run interactive Q&A session."""
    print("\n" + "=" * 70)
    print("  University Course FAQ Assistant (RAG System)")
    print("=" * 70)

    # Let user choose configuration
    print("\n--- Select Configuration ---")
    print("\nEmbedding Model:")
    print("  1. all-MiniLM-L6-v2 (fast, 384d)")
    print("  2. BAAI/bge-small-en-v1.5 (accurate, 384d)")
    emb_choice = input("Choose [1/2] (default=1): ").strip() or "1"
    embedding_key = "minilm" if emb_choice == "1" else "bge-small"

    print("\nChunk Size:")
    print("  1. Small (200 chars)")
    print("  2. Medium (500 chars)")
    print("  3. Large (1000 chars)")
    chunk_choice = input("Choose [1/2/3] (default=2): ").strip() or "2"
    chunk_map = {"1": "small", "2": "medium", "3": "large"}
    chunk_key = chunk_map.get(chunk_choice, "medium")

    print("\nVector Database:")
    print("  1. ChromaDB")
    print("  2. FAISS")
    vs_choice = input("Choose [1/2] (default=1): ").strip() or "1"
    vector_store_type = "chroma" if vs_choice == "1" else "faiss"

    print("\nLLM Model:")
    print("  1. Groq - LLaMA 3.1 8B (fast)")
    print("  2. Groq - Qwen3 32B (accurate)")
    llm_choice = input("Choose [1/2] (default=1): ").strip() or "1"
    llm_map = {"1": "groq_llama", "2": "groq_qwen"}
    llm_key = llm_map.get(llm_choice, "groq_llama")

    # Initialize pipeline
    print("\nInitializing RAG pipeline...")
    pipeline = RAGPipeline(
        embedding_key=embedding_key,
        chunk_key=chunk_key,
        vector_store_type=vector_store_type,
        llm_key=llm_key,
    )
    print(f"Config: {pipeline.get_config_summary()}")

    # Index documents
    print("\nIndexing documents...")
    pipeline.index_documents()

    # Interactive Q&A loop
    print("\n--- Ready! Ask questions about university courses ---")
    print("Type 'quit' or 'exit' to stop.\n")

    sample_questions = [
        "What are the prerequisites for Machine Learning course?",
        "Who teaches Data Structures and what is their office hours?",
        "What is the attendance policy?",
        "How do I apply for M.Tech admission?",
        "What facilities does the AI/ML lab have?",
    ]
    print("Sample questions you can try:")
    for i, q in enumerate(sample_questions, 1):
        print(f"  {i}. {q}")
    print()

    while True:
        query = input("Your question: ").strip()
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        try:
            result = pipeline.generate(query)
            print_result(result)
        except Exception as e:
            print(f"Error: {e}")
        print()


def demo_mode():
    """Run a quick demo with preset questions."""
    print("\n" + "=" * 70)
    print("  University Course FAQ Assistant - Demo Mode")
    print("=" * 70)

    # Use default config (Groq LLaMA as fallback-friendly default)
    pipeline = RAGPipeline(
        embedding_key="minilm",
        chunk_key="medium",
        vector_store_type="chroma",
        llm_key="groq_llama",
    )
    print(f"\nConfig: {pipeline.get_config_summary()}")

    print("Indexing documents...")
    pipeline.index_documents()

    questions = [
        "What are the prerequisites for the Machine Learning course and who teaches it?",
        "What is the minimum attendance requirement and what happens if I don't meet it?",
        "How can I apply for M.Tech in AI and Machine Learning? What is the selection criteria?",
        "What are the computer lab timings and what software is available for students?",
        "What is the grading system and how is CGPA calculated?",
    ]

    print(f"\nRunning demo with {len(questions)} questions...\n")
    for question in questions:
        result = pipeline.generate(question)
        print_result(result)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo_mode()
    else:
        interactive_mode()
