import json
import pytest

from hallucination_detector.core import analyze_offline
from hallucination_detector.gemini import (
    GeminiVerificationError,
    build_payload,
    parse_verification,
    verify_with_gemini,
)


@pytest.fixture
def cases():
    return analyze_offline("The company provides free shipping above $50.", {
        "policy": "The company provides free shipping above $50."
    })


def test_payload_uses_only_retrieved_evidence(cases):
    payload = build_payload(cases)
    assert payload[0]["claim_id"] == "C1"
    assert payload[0]["evidence"][0]["evidence_id"] == "E1"


def test_valid_response(cases):
    value = json.dumps({"assessments": [{
        "claim_id": "C1", "verdict": "Supported", "evidence_ids": ["E1"],
        "reason": "The source explicitly states this."
    }]})
    output = parse_verification(value, cases)
    assert output[0].verdict == "Supported"
    assert output[0].method == "Gemini semantic review"


def test_rejects_fabricated_citation(cases):
    value = json.dumps({"assessments": [{
        "claim_id": "C1", "verdict": "Supported", "evidence_ids": ["E999"],
        "reason": "Not in source."
    }]})
    with pytest.raises(GeminiVerificationError):
        parse_verification(value, cases)


def test_rejects_supported_without_evidence(cases):
    value = json.dumps({"assessments": [{
        "claim_id": "C1", "verdict": "Supported", "evidence_ids": [],
        "reason": "Trust me."
    }]})
    with pytest.raises(GeminiVerificationError):
        parse_verification(value, cases)


def test_rejects_missing_claim(cases):
    with pytest.raises(GeminiVerificationError):
        parse_verification('{"assessments": []}', cases)


def test_rejects_invalid_json(cases):
    with pytest.raises(GeminiVerificationError):
        parse_verification("not JSON", cases)


def test_empty_key_is_rejected_before_network_call(cases):
    with pytest.raises(GeminiVerificationError):
        verify_with_gemini(cases, "")
