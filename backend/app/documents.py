from io import BytesIO

from pypdf import PdfReader


def decode_text_bytes(data: bytes) -> str:
    """Decode .txt / .md style content; handles UTF-8 BOM and common Windows UTF-16 saves."""
    if not data:
        return ""
    if len(data) >= 2 and data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    return data.decode("utf-8", errors="replace")


def extract_text_from_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            parts.append(t)
    return "\n\n".join(parts)


_TEXT_LIKE = (
    ".txt",
    ".md",
    ".log",
    ".csv",
    ".json",
    ".xml",
    ".html",
    ".htm",
    ".rst",
    ".adoc",
)


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    name = (filename or "").strip().lower()
    base = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]

    if base.endswith(".pdf") or name.endswith(".pdf"):
        return extract_text_from_pdf(data)

    if any(base.endswith(ext) for ext in _TEXT_LIKE) or "." not in base:
        return decode_text_bytes(data)

    raise ValueError(
        f"Unsupported file type: {filename!r}. Use PDF or a text-based file ({', '.join(_TEXT_LIKE)})."
    )


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + chunk_size, n)
        piece = text[i:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        i = max(end - chunk_overlap, i + 1)
    return chunks
