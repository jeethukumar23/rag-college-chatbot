"""Streamlit chat interface for the dataset-grounded RAG chatbot."""
import io
import os

import streamlit as st
from groq import Groq

from src.data_loader import load_dataset, build_documents
from src.rag_engine import RAGEngine

DEFAULT_DATASET = "data/college_faq.csv"
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
st.set_page_config(page_title="Dataset RAG Chatbot", page_icon="🎓")
st.title("🎓 Dataset-Grounded Chatbot")
st.caption("Answers come only from the loaded dataset. Unsupported questions are refused.")


@st.cache_resource(show_spinner="Embedding dataset and building FAISS index...")
def get_engine(csv_bytes: bytes | None):
    source = io.BytesIO(csv_bytes) if csv_bytes else DEFAULT_DATASET
    df = load_dataset(source)
    engine = RAGEngine(build_documents(df))
    return engine, len(df), df.attrs.get("dropped_rows", 0)


with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader(
        "Upload your own CSV (needs 'question' and 'answer' columns)", type="csv"
    )
    model = st.selectbox("Groq model", MODELS)
    top_k = st.slider("Top-k records retrieved", 1, 8, 3)
    threshold = st.slider("Minimum similarity to answer", 0.0, 1.0, 0.30, 0.01)
    show_sources = st.checkbox("Show retrieved sources", value=True)

    api_key = os.getenv("GROQ_API_KEY") or st.text_input("Groq API key", type="password")

    if st.button("Clear chat"):
        st.session_state.messages = []

if not api_key:
    st.info("Enter your Groq API key in the sidebar (or set GROQ_API_KEY) to start.")
    st.stop()

try:
    engine, n_records, dropped = get_engine(uploaded.getvalue() if uploaded else None)
except Exception as e:  # show dataset problems in the UI instead of crashing
    st.error(f"Could not load dataset: {e}")
    st.stop()

with st.sidebar:
    st.success(f"Loaded {n_records} records ({dropped} dropped during cleaning)")

client = Groq(api_key=api_key)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_sources and msg.get("sources"):
            with st.expander("Retrieved sources"):
                for i, s in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**[{i}] {s['question']}**  \n"
                        f"Similarity: `{s['score']:.3f}` · Category: {s['category']}  \n"
                        f"{s['answer']}"
                    )

if question := st.chat_input("Ask a question about the dataset..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching dataset..."):
            try:
                answer, hits = engine.answer(
                    question, client, model, top_k=top_k, threshold=threshold
                )
            except Exception as e:
                answer, hits = f"Error calling the LLM: {e}", []
        st.markdown(answer)
        if show_sources and hits:
            with st.expander("Retrieved sources"):
                for i, s in enumerate(hits, start=1):
                    st.markdown(
                        f"**[{i}] {s['question']}**  \n"
                        f"Similarity: `{s['score']:.3f}` · Category: {s['category']}  \n"
                        f"{s['answer']}"
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": hits}
    )
