import os
import sys
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_URL = os.getenv("VERA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="VERA", page_icon="V", layout="wide")
st.title("VERA — Verified Evidence-grounded Reasoning Assistant")


def get_result(question: str) -> dict:
    try:
        response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=180)
        response.raise_for_status()
        return response.json()
    except Exception:
        from src.orchestration.pipeline import run_pipeline

        return run_pipeline(question)


question = st.text_input(
    "Question",
    value="Does cracking your knuckles cause arthritis?",
)
verify = st.button("Verify", type="primary")

if verify and question.strip():
    with st.spinner("Retrieving evidence, checking claims, and ranking answers..."):
        result = get_result(question.strip())
    best = result.get("best") or {}
    st.subheader("Selected answer")
    if result.get("abstain"):
        st.warning("Low confidence: VERA recommends abstaining or asking a human expert.")
    st.write(best.get("answer") or "No answer could be produced.")
    left, middle, right = st.columns(3)
    left.metric("Rank score", f"{best.get('final_score', 0):.3f}")
    middle.metric("Confidence", f"{best.get('confidence', 0):.3f}")
    right.metric("Cost (USD)", f"{result.get('cost_usd', 0):.6f}")
    st.info(result.get("disagreement", {}).get("note", ""))
    st.caption(
        f"Retrieval: {result.get('retrieval', {}).get('mode', 'bm25')} | "
        f"Latency: {result.get('latency_ms', 0):.0f} ms"
    )

    st.subheader("Evidence")
    for index, doc in enumerate(result.get("evidence", []), start=1):
        with st.expander(f"[{index}] {doc.get('title', 'Evidence')} — {doc.get('source', '')}"):
            st.write(doc.get("text", ""))
            st.caption(f"id: {doc.get('id', '')} | score: {doc.get('score', 0):.4f}")

    st.subheader("Candidate answers")
    for candidate in result.get("candidates", []):
        label = (
            f"{candidate.get('model')} — score {candidate.get('final_score', 0):.3f} "
            f"| confidence {candidate.get('confidence', 0):.3f} "
            f"| {'offline' if candidate.get('offline') else candidate.get('used_model')}"
        )
        with st.expander(label, expanded=False):
            st.markdown("**Answer**")
            st.write(candidate.get("answer", ""))
            st.markdown("**Atomic claims and NLI verdicts**")
            for claim, check in zip(candidate.get("claims", []), candidate.get("claim_checks", [])):
                st.write(f"- `{check.get('label')}` ({check.get('score', 0):.3f}) — {claim}")
            if candidate.get("error"):
                st.caption(candidate["error"])
            st.json(candidate.get("features", {}))
