"""Run the test questions through the full RAG pipeline and save results.

Usage:  GROQ_API_KEY=... python run_tests.py
Output: tests/test_results.csv  (fill in the grounded? column by hand)
"""
import os

import pandas as pd
from groq import Groq

from src.data_loader import load_dataset, build_documents
from src.rag_engine import RAGEngine

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TOP_K = 3
THRESHOLD = 0.30

df = load_dataset("data/college_faq.csv")
engine = RAGEngine(build_documents(df))
client = Groq(api_key=os.environ["GROQ_API_KEY"])
tests = pd.read_csv("tests/test_questions.csv")

rows = []
for _, t in tests.iterrows():
    answer, hits = engine.answer(t["question"], client, MODEL, TOP_K, THRESHOLD)
    rows.append({
        "id": t["id"],
        "type": t["type"],
        "question": t["question"],
        "expected_answer": t["expected_answer"],
        "actual_answer": answer,
        "top_source_question": hits[0]["question"] if hits else "",
        "top_score": round(hits[0]["score"], 3) if hits else None,
        "grounded": "",  # fill in manually: yes / no
    })
    print(f"[{t['id']}] {t['question']}\n  -> {answer}\n")

pd.DataFrame(rows).to_csv("tests/test_results.csv", index=False)
print("Saved tests/test_results.csv")
