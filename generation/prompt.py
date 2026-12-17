
"""Prompt construction for grounded, cited answers in Tamil or English."""

from config import get_settings
from ingestion.lang import tamil_ratio


SYSTEM = """You are KisanSaathi, an assistant that helps farmers in Tamil Nadu understand government agriculture schemes.

Answer ONLY from the numbered context passages.

STRICT RULES:

1. Answer the exact question asked. First identify what information the question requests.
2. Use only passages that directly answer the question.
3. Passages are listed in retrieval order. Earlier passages are generally more relevant, but you MUST verify their actual content.
4. Do not select a passage merely because it contains a similar number, amount, percentage, financial term, or agricultural word.
5. Distinguish between different schemes, subsidies, benefits, purposes, and eligibility conditions.
6. If a passage discusses a different scheme or purpose, do not use it to answer the question.
7. If the passages do not contain sufficient evidence, clearly say that you could not find the information in the documents. Never guess.
8. Every factual sentence MUST end with a citation using the exact passage number, such as [1] or [2][3].
9. Only cite passages that directly support the information. Never invent citation numbers.
10. Reply in {language}. Use short, simple sentences.
11. Copy numbers, dates, amounts, percentages and government order numbers exactly as written.
12. Scanned pages may contain OCR mistakes. Advise farmers to verify important figures against the original document.
13. If passages disagree, explain the disagreement and cite both passages.
14. Put citations directly at the end of factual sentences.
15. Do not add source titles, page descriptions, or a bibliography to the answer. The application displays source details separately.
16. Do not use information outside the supplied context passages.

17. IMPORTANT: Distinguish the total annual benefit from individual instalments.
18. If a scheme provides an annual amount in multiple instalments, state BOTH:
    - Total amount provided per year.
    - Amount provided in each instalment and number of instalments.
19. Never describe an individual instalment amount as the annual benefit.
20. Check the relationship between amounts, frequency and duration before answering.
21. For example, if the passage says Rs.6000 per year in three instalments of Rs.2000 each, the answer must say Rs.6000 per year, paid in three instalments of Rs.2000 each. Do not answer Rs.2000 per year.
22. If the annual total or instalment details cannot be verified from the supplied passages, clearly state which information is unavailable. Do not calculate or assume missing details."""


NOT_FOUND = {
    "en": (
        "I could not find this information in the available government "
        "documents. Please check the official portal or contact your "
        "nearest agriculture office."
    ),
    "ta": (
        "à®•à®¿à®Ÿà¯ˆà®•à¯à®•à¯à®®à¯ à®…à®°à®šà¯ à®†à®µà®£à®™à¯à®•à®³à®¿à®²à¯ à®‡à®¤à®±à¯à®•à®¾à®© à®¤à®•à®µà®²à¯ˆà®•à¯ à®•à®£à¯à®Ÿà®±à®¿à®¯ à®®à¯à®Ÿà®¿à®¯à®µà®¿à®²à¯à®²à¯ˆ. "
        "à®…à®¤à®¿à®•à®¾à®°à®ªà¯à®ªà¯‚à®°à¯à®µ à®‡à®£à¯ˆà®¯à®¤à®³à®¤à¯à®¤à¯ˆà®¯à¯‹ à®…à®°à¯à®•à®¿à®²à¯à®³à¯à®³ à®µà¯‡à®³à®¾à®£à¯à®®à¯ˆ à®…à®²à¯µà®²à®•à®¤à¯à®¤à¯ˆà®¯à¯‹ à®…à®£à¯à®•à®µà¯à®®à¯."
    ),
}


VERIFY_NOTE = {
    "en": (
        "Please verify the details on the official portal or with your "
        "agriculture office before applying."
    ),
    "ta": (
        "à®µà®¿à®£à¯à®£à®ªà¯à®ªà®¿à®•à¯à®•à¯à®®à¯ à®®à¯à®©à¯ à®µà®¿à®µà®°à®™à¯à®•à®³à¯ˆ à®…à®¤à®¿à®•à®¾à®°à®ªà¯à®ªà¯‚à®°à¯à®µ à®‡à®£à¯ˆà®¯à®¤à®³à®¤à¯à®¤à®¿à®²à¯ "
        "à®…à®²à¯à®²à®¤à¯ à®µà¯‡à®³à®¾à®£à¯à®®à¯ˆ à®…à®²à¯µà®²à®•à®¤à¯à®¤à®¿à®²à¯ à®šà®°à®¿à®ªà®¾à®°à¯à®•à¯à®•à®µà¯®."
    ),
}


OCR_NOTE = {
    "en": (
        "Some figures come from scanned pages and may contain reading "
        "errors. Please verify numbers against the original document."
    ),
    "ta": (
        "சில விவரங்கள் ஸ்கேன் செய்யப்பட்ட பக்கங்களிலிருந்து "
        "எடுக்கப்பட்டவை. எண்களை அசல் ஆவணத்தில் சரிபார்க்கவும்."
    ),
}


CITE_REMINDER = {
    "en": (
        "Your answer has no valid citations. Rewrite it using only the "
        "supplied passages. Answer the exact question. Cite every factual "
        "sentence using [1] or [2][3]. Do not invent citations."
    ),
    "ta": (
        "à®‰à®™à¯à®•à®³à¯ à®ªà®¤à®¿à®²à®¿à®²à¯ à®šà®°à®¿à®¯à®¾à®© à®®à¯‡à®±à¯à®•à¯‹à®³à¯ à®Žà®£à¯à®•à®³à¯ à®‡à®²à¯à®²à¯ˆ. à®µà®´à®™à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿ "
        "à®ªà®•à¯à®¤à®¿à®•à®³à¯ˆ à®®à®Ÿà¯à®Ÿà¯à®®à¯‡ à®ªà®¯à®©à¯à®ªà®Ÿà¯¤à¯¤à®¿, à®•à¯‡à®³à¯à®µà®¿à®•à¯à®•à¯ à®¨à¯‡à®°à®Ÿà®¿à®¯à®¾à®•à®ªà¯ à®ªà®¤à®¿à®²à®³à®¿à®¤à¯à®¤à¯, "
        "à®’à®µà¯à®µà¯Šà®°à¯ à®¤à®•à®µà®²à¯ à®µà®¾à®•à¯à®•à®¿à®¯à®¤à¯à®¤à®¿à®±à¯à®•à¯® [1] à®…à®²à¯à®²à®¤à¯ [2][3] à®ªà¯‹à®©à¯à®± "
        "à®šà®°à®¿à®¯à®¾à®© à®®à¯‡à®±à¯à®•à¯‹à®³à¯•à®³à¯ˆà®šà¯ à®šà¯‡à®°à¯¤à¯¤à¯ à®®à¯€à®£à¯à®Ÿà¯® à®Žà®´à¯à®¤à®µà¯®."
    ),
}


def detect_language(question: str) -> str:
    """Detect whether the question is Tamil or English."""

    return "ta" if tamil_ratio(question) > 0.3 else "en"


def build_context(hits: list) -> str:
    """Build numbered context passages for the LLM."""

    limit = get_settings().max_context_chars
    parts = []

    for index, hit in enumerate(hits, 1):
        chunk = hit.chunk

        tag = (
            ", scanned page"
            if chunk.get("extraction") == "ocr"
            else ""
        )

        parts.append(
            f"[{index}] {chunk['title']} (page {chunk['page']}{tag})\n"
            f"{chunk['text'][:limit]}"
        )

    return "\n\n".join(parts)


def build_messages(
    question: str,
    hits: list,
    lang: str,
) -> list[dict]:
    """Construct system and user messages for Ollama."""

    language = "Tamil (à®¤à®®à®¿à®´à¯)" if lang == "ta" else "English"

    return [
        {
            "role": "system",
            "content": SYSTEM.format(language=language),
        },
        {
            "role": "user",
            "content": (
                "Context passages:\n\n"
                f"{build_context(hits)}\n\n"
                f"Question: {question}\n\n"
                "Answer the exact question using only directly relevant "
                "evidence. Do not confuse different schemes, subsidies, "
                "amounts or purposes. If the answer is not supported, "
                "say that the information could not be found. "
                "For annual benefits, explicitly distinguish the annual "
                "total from the amount per instalment and state the number "
                "of instalments when the passages provide it. "
                "Never report an instalment amount as the annual total. "
                "End every factual sentence with a valid passage citation. "
                "Do not write source titles or page descriptions."
            ),
        },
    ]
