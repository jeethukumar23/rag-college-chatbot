"""Embedding, FAISS retrieval, and grounded answer generation via Groq."""
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

REFUSAL = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = f"""You are a university information assistant.

Rules:
1. Answer using ONLY the retrieved context provided in the user message.
2. If the context does not contain the answer, reply exactly: "{REFUSAL}"
3. Do not use outside or general knowledge. Do not guess or invent facts, names,
   numbers, dates, or policies.
4. Keep the answer concise. Cite the source number(s) you used, like [1] or [2]."""


class RAGEngine:
    def __init__(
        self,
        documents: list[dict],
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        if not documents:
            raise ValueError("No documents to index.")
        self.documents = documents
        self.embedder = SentenceTransformer(embed_model_name)

        texts = [d["text"] for d in documents]
        embeddings = self.embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit vectors -> inner product == cosine
            show_progress_bar=False,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the top-k most similar documents with their similarity scores."""
        q_vec = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        k = min(top_k, len(self.documents))
        scores, ids = self.index.search(q_vec, k)
        return [
            {**self.documents[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]

    def answer(
        self,
        question: str,
        groq_client,
        model: str,
        top_k: int = 3,
        threshold: float = 0.30,
    ) -> tuple[str, list[dict]]:
        """Retrieve context, then ask the LLM to answer from that context only."""
        hits = self.retrieve(question, top_k)

        # Guardrail: if nothing is similar enough, refuse without calling the LLM
        if not hits or hits[0]["score"] < threshold:
            return REFUSAL, hits

        context = "\n\n".join(
            f"[{i}] {h['text']}" for i, h in enumerate(hits, start=1)
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Retrieved context:\n{context}\n\nQuestion: {question}",
            },
        ]
        response = groq_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip(), hits
