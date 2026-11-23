"""Local, deterministic claim-to-evidence comparison.

These are lexical signals, not proof of factual entailment. The Gemini verifier
(optionally) offers a semantic assessment and is clearly marked as model-based.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Mapping

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_CLAIMS = 12
MAX_CHUNKS = 80
MAX_CHUNK_LENGTH = 650


@dataclass(frozen=True)
class Evidence:
    id: str
    source: str
    text: str
    similarity: float


@dataclass(frozen=True)
class Assessment:
    claim_id: str
    claim: str
    verdict: str
    confidence: float | None
    explanation: str
    evidence: tuple[Evidence, ...]
    method: str = "Lexical baseline"

    def to_dict(self) -> dict:
        item = asdict(self)
        return item


def split_claims(answer: str, limit: int = MAX_CLAIMS) -> list[str]:
    """Split answer into reviewable statements; no LLM calls."""
    cleaned = re.sub(r"\s+", " ", answer or "").strip()
    if not cleaned:
        return []
    pieces = re.split(r"(?<=[.!?])\s+(?=[\w\"'“])|\s*\n\s*[-*]\s+", cleaned)
    return [p.strip() for p in pieces if len(p.strip()) >= 8][:limit]


def split_sources(sources: Mapping[str, str], max_chunks: int = MAX_CHUNKS) -> list[tuple[str, str, str]]:
    """Chunk paragraphs/sentences into small independent passages with stable IDs."""
    out: list[tuple[str, str, str]] = []
    for name, text in sources.items():
        paragraphs = re.split(r"\n\s*\n", (text or "").strip())
        for para in paragraphs:
            para = re.sub(r"\s+", " ", para).strip()
            if not para:
                continue
            # Break long blocks at sentence boundaries; hard limit pathological input.
            sentences = re.split(r"(?<=[.!?])\s+(?=[\w\"'“])", para)
            chunk = ""
            for sentence in sentences:
                while len(sentence) > MAX_CHUNK_LENGTH:
                    head = sentence[:MAX_CHUNK_LENGTH]
                    out.append((f"E{len(out)+1}", name, head))
                    sentence = sentence[MAX_CHUNK_LENGTH:]
                    if len(out) >= max_chunks:
                        return out
                if len(chunk) + len(sentence) + 1 > MAX_CHUNK_LENGTH and chunk:
                    out.append((f"E{len(out)+1}", name, chunk))
                    chunk = ""
                    if len(out) >= max_chunks:
                        return out
                chunk = (chunk + " " + sentence).strip()
            if chunk:
                out.append((f"E{len(out)+1}", name, chunk))
                if len(out) >= max_chunks:
                    return out
    return out


def _numbers(text: str) -> set[str]:
    # Commas in 1,000 are treated as numeric separators.
    values = re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?(?!\w)", text)
    return {v.replace(",", "") for v in values}


def retrieve(claims: list[str], chunks: list[tuple[str, str, str]], top_k: int = 3) -> list[tuple[Evidence, ...]]:
    """TF-IDF retrieval over trusted input, no web or LLM calls."""
    if not claims or not chunks:
        return [tuple() for _ in claims]
    corpus = [c[2] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000)
    matrix = vectorizer.fit_transform(corpus + claims)
    sims = cosine_similarity(matrix[len(corpus):], matrix[:len(corpus)])
    output: list[tuple[Evidence, ...]] = []
    for row in sims:
        matches: list[Evidence] = []
        for index in row.argsort()[::-1][:top_k]:
            if float(row[index]) <= 0:
                continue
            eid, name, snippet = chunks[int(index)]
            matches.append(Evidence(eid, name, snippet, round(float(row[index]), 3)))
        output.append(tuple(matches))
    return output


def analyze_offline(answer: str, sources: Mapping[str, str]) -> list[Assessment]:
    """Cautious heuristic baseline. All verdicts remain unverified predictions."""
    claims = split_claims(answer)
    chunks = split_sources(sources)
    evidence_sets = retrieve(claims, chunks)
    assessments: list[Assessment] = []
    for idx, (claim, found) in enumerate(zip(claims, evidence_sets), 1):
        top = found[0] if found else None
        if top is None or top.similarity < 0.14:
            verdict = "Insufficient evidence"
            explanation = "No sufficiently similar source passage was retrieved. This does not prove the claim is false."
        elif _numbers(claim) and _numbers(top.text) and not _numbers(claim).issubset(_numbers(top.text)) and top.similarity >= 0.28:
            verdict = "Potential contradiction"
            explanation = "The claim includes numbers not found in its closest passage. Check the units and context manually."
        else:
            verdict = "Needs review"
            explanation = "Related text was retrieved, but similarity alone cannot establish that the claim is true."
        assessments.append(Assessment(
            claim_id=f"C{idx}", claim=claim, verdict=verdict, confidence=None,
            explanation=explanation, evidence=found,
        ))
    return assessments
