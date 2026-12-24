"""Measure real verdict accuracy on labelled claims. Run: python evaluate.py
Uses one AI request per claim (Groq if GROQ_API_KEY is set, else Gemini)."""
import csv
import os
import time
from pathlib import Path

from verifier import DEFAULT_MODEL, verify

key = os.getenv("GEMINI_API_KEY", "").strip()
groq = os.getenv("GROQ_API_KEY", "").strip()
if not (key or groq):
    raise SystemExit("Set the GROQ_API_KEY or GEMINI_API_KEY environment variable first.")
rows = list(csv.DictReader(open(Path(__file__).with_name("eval_claims.csv"), encoding="utf-8")))
correct = answered = 0
for row in rows:
    result = verify(row["claim"], key, os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),
                    os.getenv("GEMINI_MODEL", DEFAULT_MODEL), groq)
    answered += result.verdict != "UNVERIFIED"
    if "NOT checked" in result.explanation:
        raise SystemExit(result.explanation)
    correct += result.verdict.replace("LIKELY ", "") == row["expected"]
    print(f"{row['expected']:6} -> {result.verdict:10} {row['claim']}")
    time.sleep(30)  # stay within free-tier rate limits
print(f"\nCorrect: {correct}/{len(rows)} | Gave a verdict: {answered}/{len(rows)}")
