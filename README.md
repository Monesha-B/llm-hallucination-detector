# LLM Hallucination Detector

An open-source, document-grounded AI evaluation tool that flags potentially unsupported or contradictory claims using a free lexical baseline or optional Gemini semantic verification.

[Live demo](https://llm-hallucination-detector-demo.streamlit.app/) · [Contributing guide](CONTRIBUTING.md) · [MIT License](LICENSE)

[![CI - Tests](https://github.com/Monesha-B/llm-hallucination-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Monesha-B/llm-hallucination-detector/actions/workflows/ci.yml)

## Purpose

The project is intended for independent developers, students, researchers and small teams experimenting with document-grounded LLM evaluation. It offers an accessible starting point for inspecting retrieved evidence and reviewing model-generated claims without requiring a paid API. It is an early-stage project, not a production-grade fact checker.

## Features
- Paste a source or upload TXT, Markdown, or text-based PDF (up to 2 MB/file).
- Split an AI answer into up to 12 claims.
- Retrieve supporting passages using local TF-IDF and cosine similarity.
- Compare claims against retrieved evidence using an offline heuristic, or optionally use Gemini for semantic verdicts.
- Highlight evidence IDs and source names, export claim-level results as CSV or JSON.
- Fictional sample makes it easy to test without uploading documents or paying for API usage.
- Automated tests run offline in GitHub Actions.

**Important:** The offline baseline does not prove a statement true or false. It flags potential numeric mismatches and claims needing review. Even Gemini outputs are model-based assessments; humans must validate consequential findings. Not a general internet fact checker. PDF text extraction will not OCR scanned PDFs.

## Quick start (Mac)

```bash
git clone https://github.com/Monesha-B/llm-hallucination-detector.git
cd llm-hallucination-detector
conda create -n hallucination-detector python=3.11 -y
conda activate hallucination-detector
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit, generally `http://localhost:8501`.

## Optional Gemini API

Create `.streamlit/secrets.toml` (ignored by Git) with:

```toml
GEMINI_API_KEY = "your-existing-gemini-api-key"
```

Restart Streamlit and select `Gemini semantic review` (uses **one** API request per analysis). Default model: `gemini-3.5-flash-lite`; your Google AI Studio project must have access. Gemini free-tier availability and quotas are controlled by Google and may change. Keep billing disabled if you want to avoid charges; never commit this file.

Public visitors can use the **free offline mode** without using Gemini quota. Gemini verification is optional and limited to three requests per browser session, not a global rate limiter. For a public deployment, avoid configuring your key until you accept that strangers can consume quota. For production use, add server-side rate limiting and authentication.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub. The `.streamlit/secrets.toml` file must **not** be pushed.
2. Go to https://share.streamlit.io/ and connect the repository.
3. Entry point: `app.py`; Python: `3.11` in advanced settings.
4. Keep Secrets empty for safe offline-only mode, or add `GEMINI_API_KEY = "..."` in Cloud's Secrets settings after considering shared quota.
5. Redeploy and test the demo.

## Quality checks

```bash
python -m pytest -q
python -m compileall -q app.py hallucination_detector
```

## Structure

```text
app.py                        Streamlit dashboard
hallucination_detector/core.py    Claim splitting, retrieval, offline check
hallucination_detector/gemini.py  Optional single-call Gemini verifier
hallucination_detector/documents.py File parsing and limits
data/                          Fictional demo policy + answer
tests/                         Offline pytest tests
.github/workflows/ci.yml       Automated tests on every push / PR
.streamlit/config.toml         UI theme
```

## Technical limits / next enhancements

- Lexical comparison cannot reliably detect all paraphrases, negation, or nuanced contradictions.
- Gemini can make errors and fabricated rationales; reference passages are displayed for user verification.
- PDF parsing extracts digital text only; scanned documents need OCR.
- Limit scope to short documents (20 PDF pages, 35k chars/file) and 12 claims per analysis.
- Consider an NLI classifier and benchmark dataset for rigorous precision/recall evaluation.


## Development roadmap

These are planned improvements, not features that have already been released.

- [ ] Build a labeled benchmark of supported, contradicted and insufficient-evidence claims.
- [ ] Measure claim-level precision, recall and F1, and report retrieval quality.
- [ ] Explore natural language inference (NLI) and semantic retrieval baselines.
- [ ] Introduce a model-provider interface and evaluate additional LLM integrations.
- [ ] Improve documentation, accessibility and reproducible examples.
- [ ] Explore a reusable Python API and package distribution.
- [ ] Improve deployment safeguards, including server-side rate limiting for optional model calls.

## Contributing

Bug reports, documentation improvements and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, testing and contribution guidelines.

## License

Released under the [MIT License](LICENSE). Third-party dependencies retain their respective licenses.
