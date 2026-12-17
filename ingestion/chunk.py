"""Paragraph-aware chunking with overlap. Chunk size is in characters (Tamil tokenizes
into more tokens per character than English, so keep it conservative)."""
import re
from dataclasses import asdict, dataclass

from ingestion.lang import detect_language
from ingestion.parse import Page

CHUNK_CHARS = 1000
OVERLAP_CHARS = 150
MIN_CHUNK_CHARS = 80

_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    chunk_index: int
    language: str
    extraction: str  # text | ocr
    text: str
    n_chars: int
    ocr_conf: float | None = None  # mean OCR confidence of the page (None for text-layer pages)
    needs_review: bool = False  # low OCR confidence or unverified numbers
    flagged_numbers: str = ""  # numbers a human should verify against the scan
    source_url: str = ""
    issuer: str = ""
    doc_type: str = ""
    date_published: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _split_table(table: str, size: int) -> list[str]:
    """Split a long Markdown table by rows, repeating the header in every piece."""
    rows = table.splitlines()
    if len(table) <= size * 1.5 or len(rows) < 4:
        return [table]
    header = "\n".join(rows[:2])
    pieces, cur = [], header
    for row in rows[2:]:
        if len(cur) + len(row) + 1 > size and cur != header:
            pieces.append(cur)
            cur = header
        cur += "\n" + row
    pieces.append(cur)
    return pieces


def _has_table(chunk: str) -> bool:
    return chunk.startswith("|") or "\n|---" in chunk


def _is_table(para: str) -> bool:
    lines = [l for l in para.splitlines() if l.strip()]
    return len(lines) >= 2 and all(l.lstrip().startswith("|") for l in lines)


def _split_units(text: str) -> list[str]:
    """Paragraphs first; very long paragraphs are split into sentences. Tables stay intact."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if _is_table(para):
            units.append(para.strip())
            continue
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= CHUNK_CHARS:
            units.append(para)
        else:
            units.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return units


def _hard_split(unit: str, size: int) -> list[str]:
    return [unit[i : i + size] for i in range(0, len(unit), size)]


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for unit in _split_units(text):
        if unit.startswith("|"):  # table: its own chunk(s), header repeated if split
            caption = ""
            if buf and len(buf) <= 300:  # short heading/caption stays with its table (better retrieval)
                caption, buf = buf, ""
            elif buf:
                chunks.append(buf)
                buf = ""
            pieces = _split_table(unit, size)
            if caption:
                pieces[0] = f"{caption}\n\n{pieces[0]}"
            chunks.extend(pieces)
            continue
        pieces = _hard_split(unit, size) if len(unit) > size else [unit]
        for piece in pieces:
            if buf and len(buf) + len(piece) + 1 > size:
                chunks.append(buf)
                tail = buf[-overlap:]
                # start the overlap on a word boundary
                tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
                buf = f"{tail} {piece}".strip()
            else:
                buf = f"{buf} {piece}".strip() if buf else piece
    if buf:
        chunks.append(buf)
    # merge a tiny trailing chunk into the previous one
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_CHARS and not _has_table(chunks[-1]) and not _has_table(chunks[-2]):
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS or _has_table(c) or len(chunks) == 1]


def chunk_document(pages: list[Page], meta: dict) -> list[Chunk]:
    """Chunk page by page so every chunk keeps an exact page number for citations."""
    out: list[Chunk] = []
    idx = 0
    for page in pages:
        if not page.text.strip():
            continue
        for piece in chunk_text(page.text):
            out.append(
                Chunk(
                    chunk_id=f"{meta['id']}_p{page.number}_c{idx}",
                    doc_id=meta["id"],
                    title=meta.get("title", ""),
                    page=page.number,
                    chunk_index=idx,
                    language=detect_language(piece),
                    extraction="ocr" if page.method == "ocr" else "text",
                    ocr_conf=page.conf,
                    needs_review=page.method == "ocr" and (bool(page.low_conf_numbers) or (page.conf or 100) < 70),
                    flagged_numbers=";".join(page.low_conf_numbers),
                    text=piece,
                    n_chars=len(piece),
                    source_url=meta.get("url", ""),
                    issuer=meta.get("issuer", ""),
                    doc_type=meta.get("doc_type", ""),
                    date_published=meta.get("date_published", ""),
                )
            )
            idx += 1
    return out
