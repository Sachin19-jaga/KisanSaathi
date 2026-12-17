import re
import unicodedata
from collections import Counter
from dataclasses import replace

from ingestion.parse import Page

_TAMIL_JOINER = re.compile("(?<=[\u0b80-\u0bff])[\u200c\u200d]")
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u00a0", " ")
    text = _TAMIL_JOINER.sub("", text)  # stray ZWNJ/ZWJ after Tamil chars break matching
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_headers_footers(pages: list[Page], min_pages: int = 4, threshold: float = 0.5) -> list[Page]:
    """Drop lines repeated on >50% of pages (running headers/footers) and bare page numbers."""
    if len(pages) >= min_pages:
        counts: Counter[str] = Counter()
        for p in pages:
            for line in {l.strip() for l in p.text.splitlines() if l.strip()}:
                counts[line] += 1
        repeated = {l for l, c in counts.items() if c / len(pages) > threshold and len(l) < 120}
    else:
        repeated = set()

    cleaned = []
    for p in pages:
        lines = [
            l for l in p.text.splitlines()
            if l.strip() not in repeated and not _PAGE_NUM.match(l)
        ]
        cleaned.append(replace(p, text=normalize("\n".join(lines))))
    return cleaned
