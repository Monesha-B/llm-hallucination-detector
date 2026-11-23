"""Parse small user-provided documents safely in memory; no uploads are stored."""
from __future__ import annotations

from io import BytesIO

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_DOC_CHARS = 35_000


def extract_document(filename: str, data: bytes) -> str:
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{filename}: file must be 2 MB or smaller")
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext in ("txt", "md"):
        text = data.decode("utf-8-sig", errors="replace")
    elif ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        if len(reader.pages) > 20:
            raise ValueError(f"{filename}: PDF must have 20 pages or fewer")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError("Allowed files: PDF, TXT, MD")
    if not text.strip():
        raise ValueError(f"{filename}: no extractable text (scanned PDFs need OCR)")
    return text[:MAX_DOC_CHARS]
