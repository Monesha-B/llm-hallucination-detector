import pytest

from hallucination_detector.documents import MAX_FILE_BYTES, extract_document


def test_utf8_bom_text():
    assert extract_document("notes.txt", b"\xef\xbb\xbfA simple note.") == "A simple note."


def test_md_text():
    assert extract_document("notes.md", b"# Heading\n\nSome policy") == "# Heading\n\nSome policy"


def test_unsupported_file():
    with pytest.raises(ValueError, match="Allowed files"):
        extract_document("notes.exe", b"hello")


def test_size_limit():
    with pytest.raises(ValueError, match="2 MB"):
        extract_document("large.txt", b"x" * (MAX_FILE_BYTES + 1))


def test_empty_text():
    with pytest.raises(ValueError, match="no extractable text"):
        extract_document("empty.txt", b" ")
