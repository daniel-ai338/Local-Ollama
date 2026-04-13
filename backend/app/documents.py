"""Document loading and chunking utilities."""
from io import BytesIO

from pypdf import PdfReader

_TEXT_EXTENSIONS = {".txt", ".md", ".log", ".csv", ".json", ".xml", ".html", ".htm", ".rst", ".adoc"}


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if name.endswith(".pdf"):
        return _pdf_text(data)
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext in _TEXT_EXTENSIONS or not ext:
        return _decode(data)
    raise ValueError(f"Unsupported file type: {filename!r}. Use PDF or: {', '.join(sorted(_TEXT_EXTENSIONS))}")


def _pdf_text(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    return "\n\n".join(p.extract_text() for p in reader.pages if p.extract_text())


def _decode(data: bytes) -> str:
    if not data:
        return ""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks, i = [], 0
    while i < len(text):
        end = min(i + size, len(text))
        piece = text[i:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        i = max(end - overlap, i + 1)
    return chunks
