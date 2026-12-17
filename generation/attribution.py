
"""Question-aware citation attribution for Tamil and English answers."""

import re

import numpy as np

from config import get_settings
from retrieval.tokenize import tokenize

_CITE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_CITE_NUMS = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SPLIT = re.compile(r"(?<=[.!?।])\s+")

_ABBR = {
    "rs", "no", "nos", "dr", "sr", "smt", "shri",
    "govt", "vs", "etc", "approx", "ரூ", "எண்",
}

_STOP = {
    "the", "and", "for", "are", "this", "that", "with",
    "from", "will", "you", "your", "can", "has", "have",
    "not", "was", "were", "per", "also", "such", "any",
    "all", "must", "should", "please", "how", "what",
    "when", "where", "which", "who", "is", "of", "in",
    "to", "a", "an",
}


def split_sentences(line: str) -> list[str]:
    out = []

    for part in _SPLIT.split(line.strip()):
        if not part:
            continue

        if out and out[-1].endswith("."):
            words = out[-1].rstrip(".").split()
            last = words[-1].lower() if words else ""

            if last in _ABBR:
                out[-1] += " " + part
                continue

        out.append(part)

    return out


def _cited(sentence: str, n: int) -> list[int]:
    seen = []

    for match in _CITE_NUMS.finditer(sentence):
        for value in match.group(1).split(","):
            number = int(value)

            if 1 <= number <= n and number not in seen:
                seen.append(number)

    return seen


def _weights(sentence: str) -> dict[str, float]:
    weights = {}

    for token in tokenize(sentence):
        if (
            token in _STOP
            or len(token) < 2
            or (
                len(token) < 3
                and not token.isdigit()
                and token.isascii()
            )
        ):
            continue

        weights[token] = (
            2.0 if any(char.isdigit() for char in token) else 1.0
        )

    return weights


def _lexical(
    sentence_weights: dict[str, float],
    passage_tokens: set[str],
) -> float:
    total = sum(sentence_weights.values())

    if not total:
        return 0.0

    matched = sum(
        weight
        for token, weight in sentence_weights.items()
        if token in passage_tokens
    )

    return matched / total


def _embedding(
    sentences: list[str],
    passages: list[str],
) -> np.ndarray:
    from retrieval.embed import embed_texts

    embeddings = embed_texts(
        sentences + [passage[:1500] for passage in passages]
    )

    return (
        embeddings[:len(sentences)]
        @ embeddings[len(sentences):].T
    )


def _mark(sentence: str, citations: list[int]) -> str:
    core = _CITE.sub("", sentence).strip()

    if not citations:
        return core

    punctuation = (
        core[-1] if core and core[-1] in ".!?।" else ""
    )

    if punctuation:
        core = core[:-1]

    markers = "".join(
        f"[{number}]" for number in sorted(citations)
    )

    return f"{core} {markers}{punctuation}"


def _question_relevance(
    question: str,
    passages: list[str],
    passage_tokens: list[set[str]],
    method: str,
) -> np.ndarray:
    question_weights = _weights(question)

    lexical = np.array([
        _lexical(question_weights, tokens)
        for tokens in passage_tokens
    ])

    if method in ("embedding", "hybrid"):
        embedding = _embedding([question], passages)[0]
    else:
        embedding = np.zeros(len(passages))

    if method == "lexical":
        return lexical

    if method == "embedding":
        return embedding

    return lexical + embedding


def _topic_mask(question: str, hits: list) -> np.ndarray:
    normalized_question = (
        question.casefold()
        .replace("-", " ")
        .replace("_", " ")
    )

    pm_kisan_aliases = (
        "pm kisan",
        "pradhan mantri kisan samman nidhi",
        "பிஎம் கிசான்",
        "பிரதான் மந்திரி கிசான்",
    )

    asks_pm_kisan = any(
        alias in normalized_question
        for alias in pm_kisan_aliases
    )

    if not asks_pm_kisan:
        return np.ones(len(hits), dtype=bool)

    allowed = []

    for hit in hits:
        chunk = hit.chunk

        identity = " ".join([
            str(chunk.get("doc_id", "")),
            str(chunk.get("title", "")),
            str(chunk.get("text", "")),
        ]).casefold().replace("_", " ").replace("-", " ")

        compact_identity = identity.replace(" ", "")
        identity_tokens = set(identity.split())

        allowed.append(
            "pm kisan" in identity
            or "pmkisan" in compact_identity
            or "pmk" in identity_tokens
            or "pradhan mantri kisan samman nidhi" in identity
        )

    return np.array(allowed, dtype=bool)


def repair_citations(
    text: str,
    hits: list,
    question: str | None = None,
) -> tuple[str, list[int], list[dict]]:

    settings = get_settings()

    if not text.strip() or not hits:
        return text, [], []

    passages = [
        hit.chunk["text"]
        for hit in hits
    ]

    passage_tokens = [
        set(tokenize(passage))
        for passage in passages
    ]

    lines = text.split("\n")
    items = []

    for line_index, line in enumerate(lines):
        for sentence in split_sentences(line):
            clean = _CITE.sub("", sentence).strip()

            if clean:
                items.append((
                    line_index,
                    clean,
                    _cited(sentence, len(hits)),
                ))

    if not items:
        return text, [], []

    sentences = [
        clean for _, clean, _ in items
    ]

    lexical = np.array([
        [
            _lexical(_weights(sentence), tokens)
            for tokens in passage_tokens
        ]
        for sentence in sentences
    ])

    method = settings.attribution_method

    if method in ("embedding", "hybrid"):
        embedding = _embedding(sentences, passages)
    else:
        embedding = np.zeros_like(lexical)

    if method == "lexical":
        support = lexical
    elif method == "embedding":
        support = embedding
    else:
        support = lexical + embedding

    if question:
        relevance = _question_relevance(
            question,
            passages,
            passage_tokens,
            method,
        )
    else:
        relevance = np.ones(len(passages))

    max_relevance = float(np.max(relevance))

    if question and max_relevance > 0:
        relevant_mask = (
            relevance >= max_relevance * 0.65
        )

        relevant_mask &= _topic_mask(question, hits)

        relevance_factor = np.clip(
            relevance / max_relevance,
            0.0,
            1.0,
        )
    else:
        relevant_mask = np.ones(
            len(passages),
            dtype=bool,
        )
        relevance_factor = np.ones(len(passages))

    adjusted = support * (
        0.5 + 0.5 * relevance_factor[np.newaxis, :]
    )

    adjusted[:, ~relevant_mask] = -np.inf

    new_lines = {}
    details = []
    used = []

    for index, (line_index, clean, model) in enumerate(items):
        row = adjusted[index]

        has_relevant_passage = np.isfinite(row).any()

        weak_support = (
            method != "embedding"
            and lexical[index].max()
            < settings.attribution_weak_lex
        ) and (
            method == "lexical"
            or embedding[index].max()
            < settings.attribution_weak_emb
        )

        weak = weak_support or not has_relevant_passage

        if weak:
            # Do not retain unsupported model citations.
            final = []
            best = 0

        else:
            best = int(np.argmax(row))

            keep = [
                number
                for number in model
                if (
                    1 <= number <= len(hits)
                    and np.isfinite(row[number - 1])
                    and support[index][number - 1] > 0
                    and row[number - 1]
                    >= settings.attribution_keep_ratio * row[best]
                )
            ]

            final = keep or [best + 1]

        new_lines.setdefault(
            line_index, []
        ).append(_mark(clean, final))

        for number in final:
            if number not in used:
                used.append(number)

        details.append({
            "sentence": clean[:120],
            "model": model,
            "final": sorted(final),
            "support": (
                round(float(support[index][best]), 3)
                if not weak else 0.0
            ),
            "question_relevance": (
                round(float(relevance[best]), 3)
                if not weak else 0.0
            ),
            "weak": bool(weak),
            "unsupported": bool(weak),
            "changed": sorted(model) != sorted(final),
        })

    output = [
        " ".join(new_lines[index])
        if index in new_lines else line
        for index, line in enumerate(lines)
    ]

    return "\n".join(output), used, details
