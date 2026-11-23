"""Streamlit dashboard: LLM hallucination detector (demo + document grounding)."""
from __future__ import annotations

import csv
import io
import json
import os
from collections import Counter
from pathlib import Path

import streamlit as st

from hallucination_detector.core import MAX_CLAIMS, analyze_offline
from hallucination_detector.documents import extract_document
from hallucination_detector.gemini import (
    DEFAULT_MODEL,
    GeminiVerificationError,
    verify_with_gemini,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="LLM Hallucination Detector", page_icon="🔍", layout="wide")


def get_gemini_key() -> str:
    """Only reads server-side configuration; never displays credentials."""
    try:
        secret = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret and secret != "paste-your-key-here":
            return secret
    except (FileNotFoundError, KeyError, OSError):
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def to_report(items: list, fmt: str) -> bytes:
    rows = [
        {
            "claim_id": x.claim_id,
            "claim": x.claim,
            "verdict": x.verdict,
            "method": x.method,
            "explanation": x.explanation,
            "evidence": [
                {"id": e.id, "source": e.source, "quote": e.text, "retrieval_similarity": e.similarity}
                for e in x.evidence
            ],
        }
        for x in items
    ]
    if fmt == "json":
        return json.dumps(rows, indent=2, ensure_ascii=False).encode("utf-8")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["claim_id", "claim", "verdict", "method", "explanation", "evidence"])
    writer.writeheader()
    for row in rows:
        row["evidence"] = " | ".join(f"{e['id']}: {e['source']}" for e in row["evidence"])
        writer.writerow(row)
    return out.getvalue().encode("utf-8")


if "api_calls" not in st.session_state:
    st.session_state["api_calls"] = 0
if "source_text" not in st.session_state:
    st.session_state["source_text"] = ""
if "answer_text" not in st.session_state:
    st.session_state["answer_text"] = ""

st.title("🔍 LLM Hallucination Detector")
st.caption("Check AI-generated statements against YOUR documents, with transparent source evidence.")

with st.sidebar:
    st.header("Verification settings")
    key = get_gemini_key()
    choices = ["Local lexical baseline (free, no API)"]
    if key:
        choices.append("Gemini semantic review")
    method = st.radio("Mode", choices, index=0)
    st.caption("Local mode uses TF-IDF similarity. It cannot establish truth or detect every contradiction.")
    if key:
        st.caption(f"Gemini model: `{DEFAULT_MODEL}`")
        st.caption(f"Gemini checks this session: {st.session_state['api_calls']}/3")
    else:
        st.info("Gemini is optional. Add GEMINI_API_KEY to server-side Streamlit secrets to enable it.")
    st.divider()
    st.markdown("**Privacy & limits**")
    st.caption("Files are processed in memory, not saved by this app. Gemini mode sends the claim and retrieved passages to Google for analysis. Avoid uploading sensitive information.")
    st.caption("Maximum 12 claims, 2 MB per file. No key is required for the demo.")

st.markdown("### 1. Source documents")
col_left, col_right = st.columns([1, 1])
with col_left:
    if st.button("Load fictional demo", type="secondary"):
        st.session_state["source_text"] = (ROOT / "data/demo_source.txt").read_text(encoding="utf-8")
        st.session_state["answer_text"] = (ROOT / "data/demo_answer.txt").read_text(encoding="utf-8")
        st.session_state.pop("results", None)
        st.rerun()
    st.text_area("Paste trusted source text", height=195, key="source_text", placeholder="Paste the policy, technical documentation, research notes...")
with col_right:
    uploads = st.file_uploader("Or upload source files", type=["txt", "md", "pdf"], accept_multiple_files=True)
    st.caption("Supports multiple text-based files. Scanned PDFs without selectable text are unsupported.")

st.markdown("### 2. AI-generated answer")
st.text_area("Paste the answer to inspect", height=150, key="answer_text", placeholder="Paste the response written by an LLM...")

button_name = "Analyze with Gemini" if method == "Gemini semantic review" else "Analyze offline"
exhausted = method == "Gemini semantic review" and st.session_state["api_calls"] >= 3
if exhausted:
    st.warning("This browser session has used all three Gemini checks. Offline mode is still available.")

if st.button(button_name, type="primary", disabled=exhausted):
    sources: dict[str, str] = {}
    if st.session_state["source_text"].strip():
        sources["Pasted source"] = st.session_state["source_text"][:35_000]
    errors: list[str] = []
    for file in uploads or []:
        try:
            sources[file.name] = extract_document(file.name, file.getvalue())
        except Exception:
            errors.append(f"Could not extract text from {file.name}. Check file size, PDF text, and format.")
    if errors:
        for item in errors:
            st.error(item)
    if not sources:
        st.error("Please paste or upload at least one source document.")
    elif not st.session_state["answer_text"].strip():
        st.error("Please paste an AI-generated answer to check.")
    else:
        with st.spinner("Retrieving passages and checking claims..."):
            try:
                results = analyze_offline(st.session_state["answer_text"][:12_000], sources)
                if not results:
                    st.error("No checkable claims found. Provide one or more complete sentences.")
                else:
                    if method == "Gemini semantic review":
                        # Count the attempt before calling so failures don't allow unlimited requests.
                        st.session_state["api_calls"] += 1
                        results = verify_with_gemini(results, key)
                    st.session_state["results"] = results
                    st.session_state["last_method"] = method
                    st.success(f"Analyzed {len(results)} claim(s).")
            except GeminiVerificationError as exc:
                st.session_state.pop("results", None)
                st.error(str(exc))
            except (ValueError, RuntimeError) as exc:
                st.session_state.pop("results", None)
                st.error("Unable to process this input. Please try a shorter document or simpler text.")

if "results" in st.session_state:
    results = st.session_state["results"]
    st.divider()
    st.markdown("### 3. Claim-by-claim report")
    st.caption("This report reflects the last successful analysis. Run Analyze again after editing inputs.")
    counts = Counter(x.verdict for x in results)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Claims", len(results))
    metric_cols[1].metric("Supported (Gemini)", counts.get("Supported", 0))
    metric_cols[2].metric("Contradicted / possible", counts.get("Contradicted", 0) + counts.get("Potential contradiction", 0))
    metric_cols[3].metric("Review / insufficient", counts.get("Needs review", 0) + counts.get("Insufficient evidence", 0))

    for item in results:
        with st.container(border=True):
            st.markdown(f"**{item.claim_id} — {item.verdict}**")
            st.write(item.claim)
            st.caption(f"{item.method} · {item.explanation}")
            if not item.evidence:
                st.caption("No matching passages found.")
            for passage in item.evidence:
                st.markdown(f"**{passage.id} · {passage.source}**")
                st.write(passage.text)
                if item.method == "Lexical baseline":
                    st.caption(f"Retrieval similarity: {passage.similarity:.3f} (not factual confidence)")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download JSON report", data=to_report(results, "json"), file_name="hallucination_report.json", mime="application/json")
    with c2:
        st.download_button("Download CSV report", data=to_report(results, "csv"), file_name="hallucination_report.csv", mime="text/csv")
    st.info("A retrieved passage is not proof that a claim is correct. Confirm important findings against the original documents.")

st.divider()
st.caption("Project 4 · Python · scikit-learn · Streamlit · optional Gemini API · Pytest · GitHub Actions")
