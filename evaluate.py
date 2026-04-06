"""
Comparative Evaluation Script
Compares different RAG configurations across multiple dimensions.
"""

import sys
import os
import json
import time
from datetime import datetime
from typing import List

sys.path.insert(0, os.path.dirname(__file__))

from src.rag_pipeline import RAGPipeline

# Test questions with expected key phrases (for simple relevance checking)
TEST_QUESTIONS = [
    {
        "question": "What are the prerequisites for the Machine Learning course?",
        "expected_keywords": ["CS201", "MA201", "Linear Algebra", "Data Structures"],
    },
    {
        "question": "Who is the Head of Department and what is their email?",
        "expected_keywords": ["Ramesh Kumar", "ramesh.kumar", "Professor"],
    },
    {
        "question": "What is the minimum attendance requirement?",
        "expected_keywords": ["75%", "attendance", "mandatory"],
    },
    {
        "question": "How is CGPA calculated?",
        "expected_keywords": ["Grade Points", "Credits", "10-point", "CGPA"],
    },
    {
        "question": "What facilities does the AI/ML Lab have?",
        "expected_keywords": ["GPU", "NVIDIA", "RTX", "TensorFlow", "PyTorch"],
    },
    {
        "question": "What is the application fee for B.Tech admission?",
        "expected_keywords": ["1000", "Rs", "500", "SC/ST"],
    },
    {
        "question": "What is the placement record of the CS department?",
        "expected_keywords": ["92%", "12 LPA", "Google", "Microsoft"],
    },
    {
        "question": "When are the office hours for Dr. Priya Sharma?",
        "expected_keywords": ["Tuesday", "Friday", "2:00", "4:00"],
    },
]

# Two configurations to compare
CONFIGS = {
    "Config A": {
        "embedding_key": "minilm",
        "chunk_key": "small",
        "vector_store_type": "chroma",
        "llm_key": "groq_llama",
        "description": "MiniLM embeddings + Small chunks (200) + ChromaDB + LLaMA 3.1",
    },
    "Config B": {
        "embedding_key": "bge-small",
        "chunk_key": "large",
        "vector_store_type": "faiss",
        "llm_key": "groq_qwen",
        "description": "BGE-Small embeddings + Large chunks (1000) + FAISS + Qwen3-32B",
    },
}


def compute_keyword_recall(answer: str, expected_keywords: List[str]) -> float:
    """Simple metric: what fraction of expected keywords appear in the answer."""
    answer_lower = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords) if expected_keywords else 0.0


def compute_retrieval_relevance(retrieved_docs: List[dict], expected_keywords: List[str]) -> float:
    """Check if retrieved context contains the expected keywords."""
    all_content = " ".join(doc["content"] for doc in retrieved_docs).lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in all_content)
    return found / len(expected_keywords) if expected_keywords else 0.0


def evaluate_config(config_name: str, config: dict) -> dict:
    """Evaluate a single configuration across all test questions."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {config_name}")
    print(f"Description: {config['description']}")
    print(f"{'='*70}")

    pipeline = RAGPipeline(
        embedding_key=config["embedding_key"],
        chunk_key=config["chunk_key"],
        vector_store_type=config["vector_store_type"],
        llm_key=config["llm_key"],
    )
    pipeline.index_documents()

    results = []
    total_retrieval_time = 0
    total_generation_time = 0
    total_keyword_recall = 0
    total_retrieval_relevance = 0

    for i, test in enumerate(TEST_QUESTIONS, 1):
        print(f"\n  Q{i}: {test['question']}")
        try:
            result = pipeline.generate(test["question"])

            keyword_recall = compute_keyword_recall(
                result["answer"], test["expected_keywords"]
            )
            retrieval_relevance = compute_retrieval_relevance(
                result["retrieved_docs"], test["expected_keywords"]
            )

            total_keyword_recall += keyword_recall
            total_retrieval_relevance += retrieval_relevance
            total_retrieval_time += result["timing"]["retrieval_time"]
            total_generation_time += result["timing"]["generation_time"]

            print(f"  Answer: {result['answer'][:150]}...")
            print(f"  Keyword Recall: {keyword_recall:.2%} | "
                  f"Retrieval Relevance: {retrieval_relevance:.2%} | "
                  f"Time: {result['timing']['total_time']}s")

            results.append({
                "question": test["question"],
                "answer": result["answer"],
                "keyword_recall": keyword_recall,
                "retrieval_relevance": retrieval_relevance,
                "timing": result["timing"],
                "num_retrieved": len(result["retrieved_docs"]),
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "question": test["question"],
                "answer": f"ERROR: {e}",
                "keyword_recall": 0,
                "retrieval_relevance": 0,
                "timing": {"retrieval_time": 0, "generation_time": 0, "total_time": 0},
                "num_retrieved": 0,
            })

    n = len(TEST_QUESTIONS)
    summary = {
        "config_name": config_name,
        "description": config["description"],
        "avg_keyword_recall": round(total_keyword_recall / n, 4),
        "avg_retrieval_relevance": round(total_retrieval_relevance / n, 4),
        "avg_retrieval_time": round(total_retrieval_time / n, 4),
        "avg_generation_time": round(total_generation_time / n, 4),
        "total_questions": n,
        "results": results,
    }

    return summary


def print_comparison(summaries: List[dict]):
    """Print a side-by-side comparison table."""
    print("\n" + "=" * 70)
    print("  COMPARATIVE EVALUATION RESULTS")
    print("=" * 70)

    # Header
    print(f"\n{'Metric':<30}", end="")
    for s in summaries:
        print(f"  {s['config_name']:<25}", end="")
    print()
    print("-" * (30 + 27 * len(summaries)))

    # Metrics
    metrics = [
        ("Avg Keyword Recall", "avg_keyword_recall", True),
        ("Avg Retrieval Relevance", "avg_retrieval_relevance", True),
        ("Avg Retrieval Time (s)", "avg_retrieval_time", False),
        ("Avg Generation Time (s)", "avg_generation_time", False),
    ]

    for label, key, is_percentage in metrics:
        print(f"{label:<30}", end="")
        values = [s[key] for s in summaries]
        for v in values:
            if is_percentage:
                print(f"  {v:.2%}{'':>18}", end="")
            else:
                print(f"  {v:<25}", end="")
        print()

    # Per-question comparison
    print(f"\n{'='*70}")
    print("  PER-QUESTION BREAKDOWN")
    print(f"{'='*70}")

    for i, test in enumerate(TEST_QUESTIONS):
        print(f"\nQ{i+1}: {test['question']}")
        for s in summaries:
            r = s["results"][i]
            print(f"  [{s['config_name']}]")
            print(f"    Answer: {r['answer'][:200]}...")
            print(f"    Keyword Recall: {r['keyword_recall']:.2%} | "
                  f"Retrieval Relevance: {r['retrieval_relevance']:.2%} | "
                  f"Time: {r['timing']['total_time']}s")


def main():
    print("\n" + "=" * 70)
    print("  RAG System - Comparative Evaluation")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    summaries = []
    for config_name, config in CONFIGS.items():
        summary = evaluate_config(config_name, config)
        summaries.append(summary)

    # Print comparison
    print_comparison(summaries)

    # Save results to JSON
    output_path = os.path.join(os.path.dirname(__file__), "evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
