# Dataset-Grounded RAG Chatbot



"Dataset: Yeshiva University Q\&A, 7,336 records, from https://huggingface.co/datasets/codegood/YU\_QA."



A Retrieval-Augmented Generation chatbot that answers questions **only** from a supplied
CSV dataset. If the answer is not in the data, it says so instead of guessing.

## Architecture

```
User Question → Sentence-Transformer embedding → FAISS top-k search
     → Prompt (question + retrieved rows only) → Groq LLM → Grounded answer → Streamlit UI
```

A similarity threshold acts as a first guardrail: if no record is similar enough to the
question, the app refuses without calling the LLM at all.

## Project layout

```
rag\_college\_chatbot/
├── app.py                  # Streamlit chat UI
├── run\_tests.py            # Runs the test questions and writes results CSV
├── requirements.txt
├── README.md
├── data/
│   └── college\_faq.csv     # Sample dataset (fictional university)
├── src/
│   ├── data\_loader.py      # Load, clean, dedupe, build text documents
│   └── rag\_engine.py       # Embeddings, FAISS index, retrieval, grounded generation
└── tests/
    ├── test\_questions.csv  # 14 test questions with expected answers
    └── test\_results.csv    # Created by run\_tests.py
```

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Get a free API key at https://console.groq.com and export it:

```bash
export GROQ\_API\_KEY="your\_key\_here"     # Windows PowerShell: $env:GROQ\_API\_KEY="..."
```

## Run the chatbot

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501). You can:

* Ask questions about the default dataset.
* Upload your own CSV with `question` and `answer` columns (optional `category`).
* Change the model, top-k, and similarity threshold in the sidebar.
* Expand "Retrieved sources" under each answer to see the rows and similarity scores used.

## Run the test suite

```bash
python run\_tests.py
```

This writes `tests/test\_results.csv`. Open it, read each `actual\_answer`, and mark the
`grounded` column `yes` or `no`. Copy the results into your test report.

## Dataset cleaning

`src/data\_loader.py` does the following:

* Normalizes column names to lowercase.
* Strips whitespace and converts empty strings to missing values.
* Drops rows with a missing question or answer.
* Removes exact duplicate question/answer pairs.
* Fills a missing `category` with `General`.
* Reports how many rows were dropped in the sidebar.

## Tuning notes

* **Similarity threshold (default 0.30):** `all-MiniLM-L6-v2` with normalized vectors
scores related questions roughly 0.4 to 0.7. Raise the threshold if the bot answers
off-topic questions; lower it if it refuses valid paraphrases.
* **Model names:** Groq's catalog changes. If a model name fails, check the current list
at https://console.groq.com/docs/models and update `MODELS` in `app.py`.
* **Chunking:** Each FAQ row is one chunk. For long documents (handbooks, PDFs), split the
text into roughly 200-word chunks in `build\_documents` before indexing.

## Limitations

* The sample dataset is fictional and written for this assignment. Replace it with your
own public dataset if your instructor requires a real source, and cite that source.
* Retrieval is only as good as the dataset. Questions whose answers are spread across
many rows may need a larger top-k.
* The grounding relies on the prompt and the threshold. Human review of the test report
is still needed to confirm that answers are grounded.

