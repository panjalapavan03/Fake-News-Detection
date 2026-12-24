"""Shared text preprocessing used by training and inference."""
import re
import string

def clean_text(value: object) -> str:
    """Normalize text while preserving negation words and numbers."""
    text = str(value).lower()
    # ISOT real articles start with "CITY (Reuters) -". If kept, the model just
    # learns "Reuters means real" and the test accuracy looks falsely high.
    text = re.sub(r"^.{0,150}?\(reuters\)\s*-\s*", " ", text, flags=re.S)
    text = re.sub(r"\breuters\b", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.translate(str.maketrans({ch: " " for ch in string.punctuation}))
    return re.sub(r"\s+", " ", text).strip()
