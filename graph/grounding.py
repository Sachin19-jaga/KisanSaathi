"""Grounding checks: a fact only enters the graph if the passage itself backs it up.
Precision over recall: with a small local model, dropping doubtful facts is the right trade."""
import re
import unicodedata

from rapidfuzz import fuzz

from retrieval.tokenize import tokenize

_TD = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")
_NUM = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t).translate(_TD).lower()
    t = t.replace("\u200c", "").replace("\u200d", "").replace("|", " ")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return " ".join(t.split())


def numbers(t: str) -> list[str]:
    return [n for n in _NUM.findall(norm(t)) if len(n) >= 2 or "." in n]


def evidence_ok(evidence: str, chunk: str) -> bool:
    e, c = norm(evidence), norm(chunk)
    if len(e) < 12:
        return False
    return e in c or fuzz.partial_ratio(e, c) >= 92  # tolerate OCR spacing differences


def object_ok(obj: str, chunk: str) -> bool:
    o, c = norm(obj), norm(chunk)
    if not o or len(o) > 160:
        return False
    if any(n not in c for n in numbers(o)):  # every figure must exist in the passage
        return False
    toks = [t for t in set(tokenize(o)) if len(t) >= 3 or t.isdigit()]
    if not toks:
        return False
    ctoks = set(tokenize(c))
    return sum(t in ctoks for t in toks) / len(toks) >= 0.6


def scheme_ok(scheme: str, chunk: str, default: str | None) -> bool:
    s, c = norm(scheme), norm(chunk)
    if len(s) < 3:
        return False
    if default and norm(default) == s:
        return True
    return s in c or fuzz.partial_ratio(s, c) >= 88


def verify_fact(fact: dict, chunk: str, default_scheme: str | None) -> tuple[bool, str]:
    if not scheme_ok(fact.get("scheme", ""), chunk, default_scheme):
        return False, "scheme_not_in_passage"
    if not evidence_ok(fact.get("evidence", ""), chunk):
        return False, "evidence_not_in_passage"
    if not object_ok(fact.get("object", ""), chunk):
        return False, "object_not_in_passage"
    return True, "ok"
