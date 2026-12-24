"""NewsGuard AI - evidence-based fake news checker. Run: streamlit run app.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from text_processing import clean_text  # noqa: F401  (needed to load the saved model)
from verifier import DEFAULT_MODEL, check_input, verify

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "news_pipeline.joblib"
METRICS_FILE = BASE_DIR / "models" / "metrics.json"

st.set_page_config(page_title="NewsGuard AI", page_icon="📰", layout="wide")


def get_setting(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:  # no secrets.toml file
        value = ""
    return str(value or os.getenv(name, default)).strip()


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None


gemini_key = get_setting("GEMINI_API_KEY")
groq_key = get_setting("GROQ_API_KEY")
fact_key = get_setting("GOOGLE_FACT_CHECK_API_KEY")
model_name = get_setting("GEMINI_MODEL", DEFAULT_MODEL)

st.title("📰 Fake News Detection AI")
st.caption("Checks a news claim against fact-checks, news and Wikipedia | English")

st.sidebar.header("Status")
st.sidebar.write("AI verdicts:", "✅ Groq" if groq_key else "✅ Gemini" if gemini_key else "❌ add GROQ_API_KEY")
st.sidebar.write("Fact-check database:", "✅ on" if fact_key else "❌ optional key missing")
st.sidebar.info("The verdict can be wrong. Always open the sources.")

tab_check, tab_perf, tab_about = st.tabs(["🔍 Verify news", "📊 Model performance", "ℹ️ About"])

with tab_check:
    claim = st.text_area("News headline, article or claim", height=170, max_chars=8000,
                         placeholder="Example: India landed a spacecraft near the Moon's south pole in 2023.")
    if st.button("Verify", type="primary"):
        valid, message = check_input(claim)
        if not valid:
            st.warning(message)
        else:
            with st.spinner("Collecting evidence and checking..."):
                result = verify(claim.strip(), gemini_key, fact_key, model_name, groq_key)
            show = {"TRUE": (st.success, "✅ TRUE"), "FALSE": (st.error, "❌ FALSE"),
                    "MISLEADING": (st.warning, "⚠️ MISLEADING"),
                    "UNVERIFIED": (st.info, "❔ UNVERIFIED"),
                    "LIKELY TRUE": (st.success, "🟢 LIKELY TRUE (not fully confirmed)"),
                    "LIKELY FALSE": (st.error, "🔴 LIKELY FALSE (not fully confirmed)")}
            box, label = show[result.verdict]
            box(f"**{label}**")
            st.text(result.explanation)
            for warning in result.warnings:
                st.caption(f"⚠️ {warning}")
            if result.evidence:
                st.subheader("Sources")
                for i, e in enumerate(result.evidence, 1):
                    mark = "⭐ used · " if i in result.cited else ""
                    with st.expander(f"{mark}[{i}] {e.source}: {e.title[:90]}"):
                        st.text("\n".join(x for x in (e.title, e.date, e.snippet) if x))
                        if e.url.startswith("https://"):
                            st.link_button("Open source", e.url)

            pipeline = load_pipeline()
            if pipeline is not None and len(claim.split()) >= 6:
                fake = int(pipeline.predict([claim])[0]) == 1
                st.divider()
                st.write("**Writing-style signal:**", "FAKE-LIKE" if fake else "REAL-LIKE")
                st.caption("Based only on writing style. It is not a fact check and is weak on short headlines.")

with tab_perf:
    st.subheader("Writing-style model: held-out test results")
    if METRICS_FILE.exists():
        m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{m['accuracy'] * 100:.2f}%")
        c2.metric("Training records", f"{m['train_rows']:,}")
        c3.metric("Test records", f"{m['test_rows']:,}")
        st.dataframe(pd.DataFrame(m["classification_report"]).transpose())
        st.write("**Confusion matrix**")
        st.dataframe(pd.DataFrame(m["confusion_matrix"], index=["Actual REAL", "Actual FAKE"],
                                  columns=["Predicted REAL", "Predicted FAKE"]))
        st.warning("This measures agreement with dataset labels, not truth.")
    else:
        st.info("Run `python train_model.py` to create the model (optional).")

with tab_about:
    st.markdown("""
**How it works**
1. Searches fact-check reviews, Google News and Wikipedia.
2. An AI model judges the claim using only those sources and must cite them.
3. If evidence is weak, the answer is **UNVERIFIED** instead of a guess.

**Limitations:** English only. News search gives headlines, not full articles.
Very new, local or private events may be unverifiable. The AI can make mistakes.
""")
