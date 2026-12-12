"""Load, clean, and convert dataset rows into searchable text documents."""
import pandas as pd

REQUIRED_COLUMNS = ["question", "answer"]


def load_dataset(path_or_buffer) -> pd.DataFrame:
    """Read a CSV (path or file-like object) and return a cleaned DataFrame."""
    df = pd.read_csv(path_or_buffer)
    return clean_dataset(df)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, strip whitespace, drop blanks and duplicates."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    # Strip whitespace in text columns and turn empty strings into real NA values
    df = df.apply(lambda s: s.str.strip() if s.dtype == object else s)
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    if "category" not in df.columns:
        df["category"] = "General"
    df["category"] = df["category"].fillna("General")

    raw_count = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)           # rows with no question/answer
    df = df.drop_duplicates(subset=["question", "answer"])
    df = df.reset_index(drop=True)

    df.attrs["dropped_rows"] = raw_count - len(df)
    return df


def build_documents(df: pd.DataFrame) -> list[dict]:
    """Turn each cleaned row into one searchable text chunk.

    Each FAQ row is short and self-contained, so one row = one chunk.
    Long free-text columns would need splitting into smaller chunks instead.
    """
    documents = []
    for idx, row in df.iterrows():
        text = (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        )
        documents.append(
            {
                "id": int(idx),
                "category": row["category"],
                "question": row["question"],
                "answer": row["answer"],
                "text": text,
            }
        )
    return documents
