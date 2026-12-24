"""
Train the news classifier.

Preferred input:
  dataset/Fake.csv and dataset/True.csv (Kaggle ISOT dataset)
Fallback:
  dataset/news.csv with columns text,label (0=REAL, 1=FAKE)

Run from the project directory:
  python train_model.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from text_processing import clean_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def load_isot() -> pd.DataFrame | None:
    fake_path, true_path = DATA_DIR / "Fake.csv", DATA_DIR / "True.csv"
    if not (fake_path.exists() and true_path.exists()):
        return None
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    def combine(frame: pd.DataFrame) -> pd.Series:
        empty = pd.Series("", index=frame.index)
        title = frame["title"].fillna("").astype(str) if "title" in frame else empty
        body = frame["text"].fillna("").astype(str) if "text" in frame else empty
        # Remove the Reuters dateline before the title is added in front of it.
        body = body.str.replace(r"^.{0,150}?\(Reuters\)\s*-\s*", "", regex=True)
        return (title + " " + body).str.strip()
    fake_df = pd.DataFrame({"text": combine(fake), "label": 1})
    true_df = pd.DataFrame({"text": combine(true), "label": 0})
    return pd.concat([fake_df, true_df], ignore_index=True)

def load_normalized() -> pd.DataFrame:
    path = DATA_DIR / "news.csv"
    if not path.exists():
        raise FileNotFoundError(
            "No dataset found. Add dataset/Fake.csv and dataset/True.csv, "
            "or dataset/news.csv with text,label columns."
        )
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("dataset/news.csv must contain columns named text and label.")
    labels = df["label"]
    if labels.dtype == object:
        normalized = labels.astype(str).str.strip().str.lower()
        mapping = {"real": 0, "true": 0, "0": 0, "fake": 1, "false": 1, "1": 1}
        mapped = normalized.map(mapping)
        if mapped.isna().any():
            raise ValueError("String labels must be REAL/FAKE or TRUE/FALSE.")
        df["label"] = mapped.astype(int)
    else:
        df["label"] = pd.to_numeric(labels, errors="raise").astype(int)
    return df[["text", "label"]]

def main() -> None:
    df = load_isot()
    dataset_name = "ISOT Fake.csv + True.csv"
    if df is None:
        df = load_normalized()
        dataset_name = "dataset/news.csv"

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 30]
    df = df[df["label"].isin([0, 1])]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    counts = df["label"].value_counts()
    if len(counts) != 2 or counts.min() < 10:
        raise ValueError("Need at least 10 unique examples for each label (0=REAL, 1=FAKE).")
    if len(df) < 1000:
        print("WARNING: This is a small dataset. Results will not generalize reliably.")
        print("Replace the starter data with the full ISOT Fake.csv and True.csv files.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )

    # A single sklearn pipeline prevents preprocessing/vectorizer mismatch at inference.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            stop_words=None,
            ngram_range=(1, 2),
            max_features=100_000,
            min_df=2,
            sublinear_tf=True,
        )),
        ("classifier", CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=42),
            method="sigmoid",
            cv=3,
        )),
    ])
    print(f"Training on {len(X_train):,} rows; testing on {len(X_test):,} rows...")
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["REAL", "FAKE"], output_dict=True, zero_division=0
    )
    metrics = {
        "dataset_name": dataset_name,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "label_mapping": {"0": "REAL", "1": "FAKE"},
        "note": "Metrics measure agreement with dataset labels, not universal factual truth."
    }

    joblib.dump(pipeline, MODEL_DIR / "news_pipeline.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Dataset: {dataset_name}")
    print(f"Rows: {len(df):,} | Accuracy: {metrics['accuracy']:.4f}")
    print(classification_report(y_test, predictions, target_names=["REAL", "FAKE"], zero_division=0))
    print(f"Saved model to {MODEL_DIR / 'news_pipeline.joblib'}")
    print(f"Saved metrics to {MODEL_DIR / 'metrics.json'}")

if __name__ == "__main__":
    main()
