"""Script-based language detection (no extra dependency)."""


def tamil_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    tamil = sum(1 for c in letters if "\u0b80" <= c <= "\u0bff")
    return tamil / len(letters)


def detect_language(text: str) -> str:
    r = tamil_ratio(text)
    if r > 0.7:
        return "ta"
    if r < 0.1:
        return "en"
    return "mixed"
