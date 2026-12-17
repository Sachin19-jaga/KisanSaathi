"""OCR post-processing: numbers, duplicates, noise lines."""
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")
_NUM_CONFUSABLE = str.maketrans("OoIl|SBZ", "00111582")
_NUMLIKE = re.compile(r"^[0-9OoIl|SBZ.,/:\-()]+$")
_HAS_DIGIT = re.compile(r"[0-9\u0be6-\u0bef]")


@dataclass
class Line:
    top: int
    text: str
    conf: float = 100.0
    para: int = 0


_TAMIL_JOINER = re.compile("(?<=[\u0b80-\u0bff])[\u200c\u200d]")


def strip_tamil_joiners(text: str) -> str:
    """Tesseract's Tamil model emits an invisible ZWNJ after every pulli ('க்\u200c'), which breaks
    string matching against normal Tamil text. Remove joiners that follow Tamil characters."""
    return _TAMIL_JOINER.sub("", text)


def normalize_digits(text: str) -> str:
    """Tamil digits -> ASCII so queries like '2000' match; also strips stray joiners."""
    return strip_tamil_joiners(text.translate(TAMIL_DIGITS))


def fix_numeric_token(tok: str) -> str:
    """Fix O/0, l/1, S/5, B/8 confusions, only in tokens that are mostly digits."""
    if len(tok) < 2 or not _NUMLIKE.match(tok):
        return tok
    digits = sum(c.isdigit() for c in tok)
    if digits == 0:
        return tok
    if digits / len(tok) >= 0.5:
        return tok.translate(_NUM_CONFUSABLE)
    # amounts/dates like "1,OOO": a separator plus only O/o/I/l as non-digits is unambiguous enough
    letters = {c for c in tok if c.isalpha() or c == "|"}
    if letters <= set("OoIl|") and any(c in ",./:-" for c in tok):
        return tok.translate(_NUM_CONFUSABLE)
    return tok


def fix_numbers(text: str) -> str:
    return " ".join(fix_numeric_token(t) for t in text.split(" "))


def _mixed_script_ratio(text: str) -> float:
    """Share of tokens that mix Tamil and Latin letters (typical of hallucinated OCR garbage)."""
    toks = [t for t in text.split() if len(t) > 1]
    if not toks:
        return 0.0
    mixed = sum(
        1 for t in toks
        if any("\u0b80" <= c <= "\u0bff" for c in t) and any(c.isascii() and c.isalpha() for c in t)
    )
    return mixed / len(toks)


def is_noise_line(line: Line) -> bool:
    compact = line.text.replace(" ", "")
    if not compact:
        return True
    alnum = sum(c.isalnum() for c in compact)
    if alnum / len(compact) < 0.4 and len(compact) < 30:
        return True
    if line.conf < 30:
        return True
    return line.conf < 70 and _mixed_script_ratio(line.text) > 0.3


def dedupe_lines(lines: list[Line], window: int = 3, threshold: int = 96) -> list[Line]:
    """Drop lines that (almost) repeat one of the previous few lines."""
    kept: list[Line] = []
    for ln in lines:
        t = ln.text.strip()
        dup = len(t) > 12 and any(fuzz.ratio(t, k.text.strip()) >= threshold for k in kept[-window:])
        if not dup:
            kept.append(ln)
    return kept


def low_conf_numbers(words: list, thresh: float = 85.0, limit: int = 25) -> list[str]:
    """Numeric tokens the engine was unsure about -> candidates for human review."""
    out: list[str] = []
    for w in words:
        if w.conf < thresh and sum(c.isdigit() for c in w.text.translate(TAMIL_DIGITS)) >= 2:
            tok = w.text.translate(TAMIL_DIGITS)
            if tok not in out:
                out.append(tok)
        if len(out) >= limit:
            break
    return out


def postprocess_lines(lines: list[Line]) -> tuple[list[Line], int]:
    before = len(lines)
    lines = [ln for ln in lines if not is_noise_line(ln)]
    lines = dedupe_lines(lines)
    for ln in lines:
        ln.text = fix_numbers(normalize_digits(ln.text))
    return lines, before - len(lines)
