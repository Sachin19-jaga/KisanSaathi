"""Tokenizer for BM25 over Tamil + English.

Python's \\w drops Tamil vowel signs (they are combining marks), so words would be cut in pieces.
Tamil is agglutinative (விவசாயி / விவசாயிகள் / விவசாயிகளுக்கு), so for long Tamil words we also index a
prefix stem (first 5 grapheme clusters). Crude but effective for retrieval; Phase 3 evaluation will show
whether it helps.
"""
import regex

_WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")
_GRAPHEME = regex.compile(r"\X")
STEM_GRAPHEMES = 5


def _is_tamil(w: str) -> bool:
    return any("\u0b80" <= c <= "\u0bff" for c in w)


def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for w in _WORD.findall(text.lower()):
        toks.append(w)
        if _is_tamil(w):
            g = _GRAPHEME.findall(w)
            if len(g) > STEM_GRAPHEMES:
                toks.append("".join(g[:STEM_GRAPHEMES]))
    return toks
