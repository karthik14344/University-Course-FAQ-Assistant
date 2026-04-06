# Retrieval-Augmented Generation (RAG) for Domain-Specific Question Answering

## Assignment Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system for a **University Course FAQ Assistant**. The system answers student queries about the Department of Computer Science using a domain-specific knowledge base, by retrieving relevant documents and generating accurate answers using Large Language Models.

**Domain Chosen:** University Course Assistant (Department of Computer Science)

---

## Problem Statement

Large Language Models (LLMs) sometimes generate incorrect or hallucinated responses due to lack of domain-specific knowledge. RAG mitigates this limitation by:

1. Retrieving relevant documents from an external knowledge source
2. Injecting them into the prompt context
3. Generating a grounded, accurate response

This system demonstrates a complete RAG pipeline with modular, configurable components and comparative evaluation across multiple configurations.

---

## System Architecture

```
User Query
    |
    v
+-------------------+
| Embedding Model   |  (HuggingFace sentence-transformers)
| - all-MiniLM-L6-v2|
| - BAAI/bge-small  |
+-------------------+
    |
    v
+-------------------+
| Vector Database   |  (Semantic Search + Ranking)
| - ChromaDB        |
| - FAISS           |
+-------------------+
    |
    v  (Top-K relevant chunks)
+-------------------+
| Prompt Builder    |  (Context + Question -> Prompt)
+-------------------+
    |
    v
+-------------------+
| LLM Generation    |  (via Groq API)
| - LLaMA 3.1 8B   |
| - Qwen3 32B      |
+-------------------+
    |
    v
  Answer
```

---

## Project Structure

```
Graded-Assignment/
|
|-- knowledge_base/                # Domain-specific documents
|   |-- courses.txt                # Course catalog (7 CS courses)
|   |-- admissions.txt             # B.Tech, M.Tech, PhD admission info
|   |-- academic_policies.txt      # Grading, attendance, exam policies
|   |-- faculty.txt                # Faculty profiles (8 professors)
|   |-- campus_facilities.txt      # Labs, library, placements, clubs
|
|-- src/                           # Source modules
|   |-- __init__.py
|   |-- document_loader.py         # Document ingestion & preprocessing
|   |-- chunking.py                # Text chunking strategies
|   |-- embeddings.py              # Embedding generation (HuggingFace)
|   |-- vector_store.py            # Vector DB operations (ChromaDB + FAISS)
|   |-- rag_pipeline.py            # Main RAG pipeline & LLM integration
|
|-- vector_stores/                 # Persisted vector indices (auto-generated)
|-- main.py                        # Interactive demo & demo mode
|-- evaluate.py                    # Comparative evaluation script
|-- config.py                      # All configurations (models, chunks, keys)
|-- requirements.txt               # Python dependencies
|-- .env.example                   # Template for API keys
|-- .env                           # Actual API keys (not committed)
|-- evaluation_results.json        # Evaluation output (auto-generated)
|-- README.md                      # This file
```

---

## System Components (Detailed)

### 1. Document Ingestion and Preprocessing (`src/document_loader.py`)

- Loads all `.txt` files from the `knowledge_base/` directory
- Preprocesses text: normalizes whitespace, removes excessive blank lines, strips leading/trailing spaces
- Each document is stored as a dictionary with `content` and `metadata` (source filename, filepath)
- **Total documents:** 5 files covering courses, admissions, policies, faculty, and facilities

### 2. Text Chunking Strategy (`src/chunking.py`)

Uses **Recursive Character Text Splitting** from LangChain with configurable chunk sizes:

| Configuration | Chunk Size | Overlap | Total Chunks |
|---------------|-----------|---------|-------------|
| Small         | 200 chars | 50      | 158 chunks  |
| Medium        | 500 chars | 100     | 67 chunks   |
| Large         | 1000 chars| 200     | 31 chunks   |

**Separators used:** `\n\n` > `\n` > `. ` > ` ` > `` (hierarchical splitting)

**Key Finding:** Smaller chunks (200 chars) create more granular pieces but may lose context across chunk boundaries. Larger chunks (1000 chars) preserve more context within each chunk, leading to better retrieval for questions requiring multiple related facts.

### 3. Embedding Generation (`src/embeddings.py`)

Two HuggingFace sentence-transformer models are used:

| Model | Dimensions | Size | Characteristics |
|-------|-----------|------|-----------------|
| `all-MiniLM-L6-v2` | 384 | ~90 MB | Fast, general-purpose, good baseline |
| `BAAI/bge-small-en-v1.5` | 384 | ~130 MB | Better semantic understanding, optimized for retrieval |

- Both models run **locally** (no API key needed)
- Models are downloaded automatically on first run from HuggingFace Hub
- Embeddings are generated using the `SentenceTransformer` library

### 4. Vector Database Storage and Retrieval (`src/vector_store.py`)

Two vector databases are implemented:

#### ChromaDB
- Persistent storage on disk
- Uses **cosine similarity** for ranking (`hnsw:space: cosine`)
- Built-in document and metadata storage
- Collection-based organization

#### FAISS (Facebook AI Similarity Search)
- Uses **Inner Product** with L2-normalized vectors (equivalent to cosine similarity)
- Stores documents and metadata separately in JSON
- Index persisted to disk as `.faiss` file
- Highly efficient for large-scale similarity search

**Both databases support:**
- Adding documents with embeddings and metadata
- Top-K retrieval with similarity scores
- Persistence across sessions

### 5. Prompt Engineering with Retrieved Context (`src/rag_pipeline.py`)

**System Prompt:**
```
You are a helpful university course assistant for the Department of
Computer Science at NIT. Answer the student's question based ONLY on
the provided context. If the context does not contain enough information
to answer the question, say "I don't have enough information to answer
that question based on the available documents." Be concise, accurate,
and helpful.
```

**RAG Prompt Template:**
```
Context (retrieved from university knowledge base):
---
[Source: courses.txt | Relevance: 0.847]
<chunk content>

[Source: faculty.txt | Relevance: 0.792]
<chunk content>
---

Student's Question: <user question>

Answer:
```

**Key design decisions:**
- Context includes source attribution and relevance scores for transparency
- System prompt enforces grounded answers (no hallucination)
- Top-5 chunks are retrieved by default for each query

### 6. LLM-Based Answer Generation (`src/rag_pipeline.py`)

Two LLMs accessed via the **Groq API** (free tier):

| Model | Parameters | Characteristics |
|-------|-----------|-----------------|
| `llama-3.1-8b-instant` | 8B | Very fast (~0.2s), concise answers |
| `qwen/qwen3-32b` | 32B | Slower (~7s), more detailed and accurate answers |

- Temperature set to **0.3** for consistent, factual responses
- Max output tokens: **1024**
- Both models accessed through the same Groq API interface

---

## How to Run

### Prerequisites

- Python 3.11+
- Conda (recommended) or pip
- Groq API key ([Get free key](https://console.groq.com/keys))

### Setup

```bash
# 1. Create and activate conda environment
conda create -n rag-env python=3.11 -y
conda activate rag-env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Running the System

```bash
# Interactive mode - choose your own configuration
python main.py

# Demo mode - runs 5 preset questions with default config
python main.py --demo

# Comparative evaluation - runs both configs and generates report
python evaluate.py
```

### Interactive Mode Options

```
Embedding Model:
  1. all-MiniLM-L6-v2 (fast, 384d)
  2. BAAI/bge-small-en-v1.5 (accurate, 384d)

Chunk Size:
  1. Small (200 chars)
  2. Medium (500 chars)
  3. Large (1000 chars)

Vector Database:
  1. ChromaDB
  2. FAISS

LLM Model:
  1. Groq - LLaMA 3.1 8B (fast)
  2. Groq - Qwen3 32B (accurate)
```

---

## Comparative Evaluation

### Configurations Compared

| Component | Config A | Config B |
|-----------|----------|----------|
| **Embedding Model** | all-MiniLM-L6-v2 (384d) | BAAI/bge-small-en-v1.5 (384d) |
| **Chunk Size** | Small (200 chars, 158 chunks) | Large (1000 chars, 31 chunks) |
| **Vector Database** | ChromaDB | FAISS |
| **LLM** | LLaMA 3.1 8B (via Groq) | Qwen3 32B (via Groq) |

### Evaluation Metrics

| Metric | Config A | Config B |
|--------|----------|----------|
| **Avg Keyword Recall** | 40.83% | **100.00%** |
| **Avg Retrieval Relevance** | 63.75% | **96.88%** |
| **Avg Retrieval Time** | **0.0166s** | 0.0174s |
| **Avg Generation Time** | **0.2295s** | 7.2726s |

### Per-Question Results

| # | Question | Config A Recall | Config B Recall |
|---|----------|----------------|----------------|
| 1 | Prerequisites for Machine Learning? | 75.00% | **100.00%** |
| 2 | Head of Department and email? | 0.00% | **100.00%** |
| 3 | Minimum attendance requirement? | 66.67% | **100.00%** |
| 4 | How is CGPA calculated? | 75.00% | **100.00%** |
| 5 | AI/ML Lab facilities? | 60.00% | **100.00%** |
| 6 | B.Tech application fee? | 0.00% | **100.00%** |
| 7 | CS placement record? | 50.00% | **100.00%** |
| 8 | Dr. Priya Sharma office hours? | 0.00% | **100.00%** |

### Analysis

#### Config B outperforms Config A significantly in answer quality:

1. **Chunk Size Impact (Most significant factor):**
   - Small chunks (200 chars) in Config A split information across boundaries, causing the retriever to miss critical context. For example, Q2 (HOD info) and Q8 (office hours) returned "I don't have enough information" because the relevant facts were split across multiple small chunks.
   - Large chunks (1000 chars) in Config B keep related information together, so the retriever returns complete context. This resulted in 100% keyword recall across all questions.

2. **Embedding Model Impact:**
   - BGE-Small (Config B) showed better retrieval relevance (96.88% vs 63.75%), indicating superior semantic matching for this domain.
   - MiniLM (Config A) is a general-purpose model and may not capture domain-specific nuances as effectively.

3. **LLM Impact:**
   - Qwen3-32B (Config B) produced more thorough answers with reasoning (visible `<think>` tags), capturing all expected keywords.
   - LLaMA 3.1-8B (Config A) was 30x faster but occasionally missed details even when context was available.

4. **Vector Database Impact:**
   - Both ChromaDB and FAISS showed nearly identical retrieval times (~0.017s), suggesting the vector database choice has minimal impact on performance for this dataset size.

#### Config A wins on speed:
   - **Generation time:** 0.23s vs 7.27s (31x faster)
   - **Total pipeline time:** ~0.25s vs ~7.3s per query
   - For latency-sensitive applications, the speed-accuracy tradeoff favors Config A.

### Key Takeaway

> **Chunk size is the single most impactful parameter** in this RAG system. Large chunks preserve document context and dramatically improve answer quality. The choice of embedding model and LLM further refines accuracy, while the vector database choice has negligible impact at this scale.

---

## Example Output

### Query: "What are the prerequisites for the Machine Learning course?"

**Retrieved Context (Top 3 chunks):**
```
[Source: courses.txt | Relevance: 0.847]
CS401: Machine Learning
Credits: 4
Prerequisites: CS201, MA201 (Linear Algebra)
Description: An introduction to machine learning covering supervised learning...

[Source: courses.txt | Relevance: 0.742]
CS201: Data Structures and Algorithms
Credits: 4
Prerequisites: CS101...

[Source: courses.txt | Relevance: 0.698]
CS451: Artificial Intelligence
Credits: 4
Prerequisites: CS401...
```

**Generated Answer:**
> The prerequisites for the Machine Learning course (CS401) are CS201 (Data Structures and Algorithms) and MA201 (Linear Algebra).

---

### Query: "What is the minimum attendance requirement?"

**Generated Answer:**
> The minimum attendance requirement is 75% in all courses (lectures + labs). Students with attendance below 75% will not be allowed to sit for the end-semester examination. Medical leave can be granted with valid medical certificates submitted within 7 days of returning to campus, with a maximum of 10 days medical leave per semester.

---

### Query: "What is the placement record of the CS department?"

**Generated Answer:**
> The placement record of the CS department is as follows:
> - Average placement rate for CS students: 92%
> - Average package: Rs. 12 LPA (Lakhs Per Annum)
> - Highest package (2024): Rs. 45 LPA
> - Top recruiters: Google, Microsoft, Amazon, Flipkart, TCS, Infosys, Wipro, Goldman Sachs

---

## Technologies Used

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| Text Splitting | LangChain Text Splitters |
| Embeddings | HuggingFace sentence-transformers |
| Vector DB 1 | ChromaDB |
| Vector DB 2 | FAISS (Facebook AI Similarity Search) |
| LLM Provider | Groq API |
| LLM 1 | Meta LLaMA 3.1 8B Instant |
| LLM 2 | Qwen3 32B |
| Environment | python-dotenv |
| Evaluation | Custom keyword recall + retrieval relevance metrics |

---

## Dependencies

```
langchain>=0.3.0
langchain-text-splitters>=0.3.0
sentence-transformers>=3.0.0
chromadb>=0.5.0
faiss-cpu>=1.8.0
groq>=0.9.0
python-dotenv>=1.0.0
rich>=13.0.0
tabulate>=0.9.0
numpy>=1.26.0
```

---

## Knowledge Base Details

The knowledge base consists of 5 text documents covering:

| Document | Content | Size |
|----------|---------|------|
| `courses.txt` | 7 CS courses with codes, credits, prerequisites, schedules, instructors | Detailed catalog |
| `admissions.txt` | B.Tech, M.Tech, PhD admission criteria, fees, process, scholarships | Complete admission guide |
| `academic_policies.txt` | Grading (10-point CGPA), attendance (75%), exams, registration, integrity | Full policy document |
| `faculty.txt` | 8 faculty members with qualifications, research areas, office hours, contact | Complete directory |
| `campus_facilities.txt` | 5 computer labs, library, software licenses, Wi-Fi, clubs, placements | Facilities overview |

---

## Conclusion

This project successfully demonstrates a modular RAG system with configurable components. The comparative evaluation reveals that:

1. **Chunk size** is the most critical parameter affecting answer quality
2. **Larger, more capable LLMs** (Qwen3-32B) produce significantly better answers at the cost of latency
3. **Specialized embedding models** (BGE-Small) outperform general-purpose ones (MiniLM) for domain-specific retrieval
4. **Vector database choice** (ChromaDB vs FAISS) has minimal performance impact at small scale
5. The system can be easily adapted to any domain by simply replacing the knowledge base documents
