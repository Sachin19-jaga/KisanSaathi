
"""Pure metric functions for retrieval and answer evaluation (no models needed, unit-tested)."""

import math
import re
import unicodedata

TAMIL_DIGITS = str.maketrans(
    "௦௧௨௩௪௫௬௭௮௯",
    "0123456789",
)

_CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")

_NUM = re.compile(
    r"\d+(?:,\d+)*(?:\.\d+)?"
)

REFUSAL_PHRASES = (
    "could not find",
    "couldn't find",
    "cannot find",
    "not found in",
    "no information",
    "not mentioned",
    "not available in the",
    "கிடைக்கவில்லை",
    "குறிப்பிடப்படவில்லை",
    "தகவல் இல்லை",
)


# ---------------- retrieval ----------------

def page_ranking(
    chunks: list[dict],
) -> list[tuple[str, int]]:
    """Retrieved chunks -> ranked unique (doc_id, page) list."""

    seen = set()
    out = []

    for c in chunks:
        key = (c["doc_id"], int(c["page"]))

        if key not in seen:
            seen.add(key)
            out.append(key)

    return out


def retrieval_metrics(
    ranked: list[tuple[str, int]],
    gold: set[tuple[str, int]],
    ks=(1, 3, 5, 10),
) -> dict:
    """Calculate hit, recall, MRR and NDCG metrics."""

    out = {}

    for k in ks:
        found = len(gold & set(ranked[:k]))

        out[f"hit@{k}"] = float(found > 0)
        out[f"recall@{k}"] = found / len(gold)
        out[f"all@{k}"] = float(found == len(gold))

    rr = 0.0

    for i, p in enumerate(ranked, 1):
        if p in gold:
            rr = 1.0 / i
            break

    out["mrr"] = rr

    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, p in enumerate(ranked[:5], 1)
        if p in gold
    )

    idcg = sum(
        1.0 / math.log2(i + 1)
        for i in range(1, min(len(gold), 5) + 1)
    )

    out["ndcg@5"] = dcg / idcg if idcg else 0.0

    return out


def suggest_threshold(
    pos_scores: list[float],
    neg_scores: list[float],
) -> dict:
    """Suggest a threshold using balanced accuracy."""

    if not pos_scores or not neg_scores:
        return {
            "threshold": None,
            "reason": "need both answerable and unanswerable questions",
        }

    best = None

    for t in sorted(set(pos_scores + neg_scores)):
        tpr = sum(s >= t for s in pos_scores) / len(pos_scores)
        tnr = sum(s < t for s in neg_scores) / len(neg_scores)

        bal = (tpr + tnr) / 2

        if (
            best is None
            or bal > best["balanced_acc"]
            or (
                bal == best["balanced_acc"]
                and t > best["threshold"]
            )
        ):
            best = {
                "threshold": round(t, 4),
                "balanced_acc": round(bal, 3),
                "answerable_kept": round(tpr, 3),
                "unanswerable_refused": round(tnr, 3),
            }

    best["n_answerable"] = len(pos_scores)
    best["n_unanswerable"] = len(neg_scores)
    best["reliable"] = len(neg_scores) >= 15

    return best


# ---------------- answers ----------------

def norm_text(t: str) -> str:
    """Normalize Unicode, Tamil digits and comma-formatted numbers."""

    t = unicodedata.normalize("NFC", t)
    t = t.translate(TAMIL_DIGITS).lower()

    # Convert 6,000 into 6000.
    t = re.sub(r"(?<=\d),(?=\d)", "", t)

    return " ".join(t.split())


def keyword_score(
    answer: str,
    keywords: list[str],
) -> float:
    """Share of expected keywords present in the answer."""

    if not keywords:
        return float("nan")

    a = norm_text(_CITE.sub("", answer))

    return sum(
        norm_text(k) in a
        for k in keywords
    ) / len(keywords)


def numbers_in(text: str) -> list[str]:
    """Extract numeric figures from text."""

    t = norm_text(_CITE.sub("", text))

    return [
        n.rstrip(".")
        for n in _NUM.findall(t)
        if len(n.replace(".", "")) >= 2 or "." in n
    ]


def number_grounding(
    answer: str,
    context: str,
) -> dict:
    """
    Check whether every numeric figure in the answer
    appears as a complete numeric token in the context.

    Examples:
        50 must not match 50.36.
        6000 should match 6,000.
        8000 must not match 6000.
        2000 should match Rs.2000/-.
    """

    nums = numbers_in(answer)
    ctx = norm_text(context)

    missing = []

    for number in nums:

        # Allow punctuation such as the decimal point in Rs.2000.
        # Still prevent 50 from matching part of 50.36.
        pattern = (
            r"(?<!\d)"
            + re.escape(number)
            + r"(?![\d.])"
        )

        if not re.search(pattern, ctx):
            missing.append(number)

    return {
        "n_numbers": len(nums),
        "ungrounded": missing,
        "ungrounded_rate": (
            len(missing) / len(nums)
            if nums
            else 0.0
        ),
    }


def is_refusal(
    answer: str,
    found_flag: bool,
) -> bool:
    """Check whether the assistant refused to answer."""

    a = answer.lower()

    return (
        (not found_flag)
        or any(p in a for p in REFUSAL_PHRASES)
    )


def citation_metrics(
    citations: list[dict],
    gold: set[tuple[str, int]],
) -> dict:
    """Calculate citation precision and citation hit."""

    cited = {
        (c["doc_id"], int(c["page"]))
        for c in citations
    }

    return {
        "has_citation": float(bool(cited)),
        "cite_precision": (
            len(cited & gold) / len(cited)
            if cited
            else float("nan")
        ),
        "cite_hit": (
            float(bool(cited & gold))
            if cited
            else 0.0
        ),
    }
