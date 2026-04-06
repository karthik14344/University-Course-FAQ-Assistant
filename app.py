"""
University Course FAQ Assistant - Streamlit Web Interface
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from src.rag_pipeline import RAGPipeline

# --- Page Config ---
st.set_page_config(
    page_title="University Course FAQ Assistant",
    page_icon="🎓",
    layout="wide",
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .source-chip {
        display: inline-block;
        background: #e8eaf6;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 2px;
        font-size: 0.85rem;
    }
    .answer-box {
        background: #f9f9f9;
        border-left: 4px solid #4CAF50;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
    .chunk-box {
        background: #fff;
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("<h1 style='text-align:center;'>🎓 University Course FAQ Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>RAG-based Question Answering System &mdash; Department of Computer Science</p>", unsafe_allow_html=True)
st.divider()

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ RAG Configuration")
    st.caption("Change these settings to compare different system configurations.")

    st.subheader("Embedding Model")
    embedding_key = st.radio(
        "Select embedding model:",
        options=["minilm", "bge-small"],
        format_func=lambda x: {
            "minilm": "all-MiniLM-L6-v2 (fast, 384d)",
            "bge-small": "BAAI/bge-small-en-v1.5 (accurate, 384d)",
        }[x],
        index=0,
    )

    st.subheader("Chunk Size")
    chunk_key = st.radio(
        "Select chunk size:",
        options=["small", "medium", "large"],
        format_func=lambda x: {
            "small": "Small (200 chars)",
            "medium": "Medium (500 chars)",
            "large": "Large (1000 chars)",
        }[x],
        index=2,
    )

    st.subheader("Vector Database")
    vector_store_type = st.radio(
        "Select vector database:",
        options=["chroma", "faiss"],
        format_func=lambda x: {"chroma": "ChromaDB", "faiss": "FAISS"}[x],
        index=0,
    )

    st.subheader("LLM Model")
    llm_key = st.radio(
        "Select LLM:",
        options=["groq_llama", "groq_qwen"],
        format_func=lambda x: {
            "groq_llama": "LLaMA 3.1 8B (fast)",
            "groq_qwen": "Qwen3 32B (accurate)",
        }[x],
        index=0,
    )

    st.divider()

    # Initialize / re-initialize pipeline button
    config_key = f"{embedding_key}_{chunk_key}_{vector_store_type}_{llm_key}"

    if st.button("🔄 Initialize Pipeline", use_container_width=True, type="primary"):
        st.session_state.pop("pipeline", None)
        st.session_state.pop("current_config", None)
        st.session_state["messages"] = []

    st.divider()
    st.caption("Built with LangChain, ChromaDB, FAISS, HuggingFace & Groq")


# --- Pipeline Initialization ---
def get_pipeline():
    config_key = f"{embedding_key}_{chunk_key}_{vector_store_type}_{llm_key}"

    if "pipeline" not in st.session_state or st.session_state.get("current_config") != config_key:
        with st.spinner("Loading embedding model and indexing documents... (first time may take a minute)"):
            pipeline = RAGPipeline(
                embedding_key=embedding_key,
                chunk_key=chunk_key,
                vector_store_type=vector_store_type,
                llm_key=llm_key,
            )
            pipeline.index_documents()
            st.session_state["pipeline"] = pipeline
            st.session_state["current_config"] = config_key

    return st.session_state["pipeline"]


# --- Initialize chat history ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- Current Config Display ---
pipeline = get_pipeline()
config_summary = pipeline.get_config_summary()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Embedding", embedding_key.upper())
with col2:
    st.metric("Chunk Size", chunk_key.capitalize())
with col3:
    st.metric("Vector DB", vector_store_type.upper())
with col4:
    st.metric("LLM", llm_key.replace("groq_", "").upper())

st.divider()

# --- Sample Questions ---
st.subheader("💡 Try a sample question")
sample_cols = st.columns(3)
sample_questions = [
    "What are the prerequisites for Machine Learning?",
    "Who is the Head of Department?",
    "What is the attendance policy?",
    "How is CGPA calculated?",
    "What facilities does the AI/ML Lab have?",
    "What is the placement record?",
]

for i, q in enumerate(sample_questions):
    col = sample_cols[i % 3]
    with col:
        if st.button(q, key=f"sample_{i}", use_container_width=True):
            st.session_state["pending_question"] = q

st.divider()

# --- Chat Display ---
st.subheader("💬 Conversation")

for msg in st.session_state["messages"]:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.write(msg["answer"])

            # Metrics row
            timing = msg.get("timing", {})
            m1, m2, m3 = st.columns(3)
            with m1:
                st.caption(f"⏱️ Retrieval: {timing.get('retrieval_time', 0)}s")
            with m2:
                st.caption(f"⏱️ Generation: {timing.get('generation_time', 0)}s")
            with m3:
                st.caption(f"⏱️ Total: {timing.get('total_time', 0)}s")

            # Retrieved chunks
            with st.expander(f"📄 Retrieved Documents ({len(msg.get('retrieved_docs', []))})"):
                for j, doc in enumerate(msg.get("retrieved_docs", []), 1):
                    source = doc["metadata"].get("source", "unknown")
                    score = doc.get("score", 0)
                    st.markdown(f"**[{j}] {source}** — Relevance: `{score:.3f}`")
                    st.code(doc["content"][:500], language=None)

# --- Chat Input ---
user_input = st.chat_input("Ask a question about the university...")

# Handle sample question click
if "pending_question" in st.session_state:
    user_input = st.session_state.pop("pending_question")

if user_input:
    # Add user message
    st.session_state["messages"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating answer..."):
            try:
                result = pipeline.generate(user_input)
                answer = result["answer"]

                # Strip <think> tags from Qwen output
                if "<think>" in answer:
                    import re
                    answer = re.sub(r"<think>.*?</think>\s*", "", answer, flags=re.DOTALL).strip()

                st.write(answer)

                # Metrics
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.caption(f"⏱️ Retrieval: {result['timing']['retrieval_time']}s")
                with m2:
                    st.caption(f"⏱️ Generation: {result['timing']['generation_time']}s")
                with m3:
                    st.caption(f"⏱️ Total: {result['timing']['total_time']}s")

                # Retrieved chunks
                with st.expander(f"📄 Retrieved Documents ({len(result['retrieved_docs'])})"):
                    for j, doc in enumerate(result["retrieved_docs"], 1):
                        source = doc["metadata"].get("source", "unknown")
                        score = doc.get("score", 0)
                        st.markdown(f"**[{j}] {source}** — Relevance: `{score:.3f}`")
                        st.code(doc["content"][:500], language=None)

                # Save to history
                st.session_state["messages"].append({
                    "role": "assistant",
                    "answer": answer,
                    "timing": result["timing"],
                    "retrieved_docs": result["retrieved_docs"],
                })
            except Exception as e:
                st.error(f"Error: {e}")

    st.rerun()
