from hallucination_detector.core import (
    MAX_CLAIMS,
    analyze_offline,
    retrieve,
    split_claims,
    split_sources,
)


def test_split_claims_empty():
    assert split_claims("   ") == []


def test_split_claims_sentences():
    assert split_claims("Refunds take 30 days. Shipping costs five dollars.") == [
        "Refunds take 30 days.", "Shipping costs five dollars."
    ]


def test_split_claims_capped():
    assert len(split_claims("This is a real sentence. " * 20)) == MAX_CLAIMS


def test_split_sources_ids_and_names():
    chunks = split_sources({"policy.txt": "Returns allowed in 30 days.\n\nShipping is free."})
    assert [x[0] for x in chunks] == ["E1", "E2"]
    assert all(x[1] == "policy.txt" for x in chunks)


def test_retrieve_ranks_relevant_document():
    chunks = split_sources({
        "returns.txt": "Returns are accepted within thirty days of the purchase date.",
        "shipping.txt": "Express delivery costs an extra seven dollars."
    })
    matched = retrieve(["Returns are accepted within thirty days."], chunks)
    assert matched[0][0].source == "returns.txt"


def test_no_sources_means_insufficient_evidence():
    report = analyze_offline("The refund period is 90 days.", {})
    assert report[0].verdict == "Insufficient evidence"
    assert report[0].evidence == ()


def test_numeric_mismatch_flagged():
    report = analyze_offline("Customers can return orders within 90 days.", {
        "policy": "Customers can return orders within 30 days."
    })
    assert report[0].verdict == "Potential contradiction"


def test_identical_text_is_not_called_proven_offline():
    report = analyze_offline("Customers can return orders within 30 days.", {
        "policy": "Customers can return orders within 30 days."
    })
    assert report[0].verdict == "Needs review"
    assert report[0].confidence is None


def test_more_than_one_source():
    report = analyze_offline("Standard shipping is free on orders over $50.", {
        "a": "We sell electronics at retail stores.",
        "b": "Standard shipping is free on orders over $50.",
    })
    assert report[0].evidence[0].source == "b"


def test_empty_answer_no_report():
    assert analyze_offline("", {"policy": "Returns within 30 days."}) == []
