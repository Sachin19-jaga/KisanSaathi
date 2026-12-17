
"""PDF -> list of pages.

Per page: use the text layer when it is good; otherwise OCR.
Pages go to OCR when they are scanned or when the text layer is garbled.

Ruled tables in text-layer pages are extracted with PyMuPDF and emitted as Markdown.
"""

import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import fitz

from ingestion.lang import tamil_ratio
from ingestion.ocr import OcrOptions, ocr_pdf_page

log = logging.getLogger("ingestion.parse")

MIN_TEXT_CHARS = 40

_LEGACY_FONT = re.compile(r"[A-Za-z][;\[\]{}`~^][A-Za-z]")


@dataclass
class Page:
    number: int
    text: str
    method: str
    reason: str = ""
    conf: float | None = None
    low_conf_numbers: list = field(default_factory=list)
    n_tables: int = 0


def looks_garbled(text: str) -> bool:
    """Detect unusable text layers (legacy-font Tamil, broken encodings)."""

    letters = [c for c in text if c.isalpha()]

    if len(letters) < 30:
        return False

    if tamil_ratio(text) > 0.3:
        return False

    accented = sum(
        1 for c in letters
        if 0xC0 <= ord(c) <= 0x17F
    )

    legacy = len(_LEGACY_FONT.findall(text))

    return (
        accented / len(letters) > 0.2
        or legacy / len(letters) * 1000 > 8
    )


def _md_table(rows: list[list]) -> str:
    rows = [
        [
            (c or "").replace("\n", " ").replace("|", "/").strip()
            for c in r
        ]
        for r in rows
    ]

    ncol = max(len(r) for r in rows)

    rows = [
        r + [""] * (ncol - len(r))
        for r in rows
    ]

    rows = [r for r in rows if any(r)]

    keep = [
        i for i in range(ncol)
        if any(r[i] for r in rows)
    ]

    rows = [
        [r[i] for i in keep]
        for r in rows
    ]

    ncol = len(keep)

    out = [
        "| " + " | ".join(rows[0]) + " |",
        "|" + "---|" * ncol
    ]

    out += [
        "| " + " | ".join(r) + " |"
        for r in rows[1:]
    ]

    return "\n".join(out)


def _text_with_tables(page: "fitz.Page") -> tuple[str, int]:
    """Extract text and ruled tables from a PDF page."""

    plain = page.get_text("text")

    try:
        found = [
            t for t in page.find_tables().tables
            if t.row_count >= 2 and t.col_count >= 2
        ]
    except Exception:
        return plain, 0

    if not found:
        return plain, 0

    items = []

    rects = [
        fitz.Rect(t.bbox)
        for t in found
    ]

    for b in page.get_text("blocks", sort=True):

        if b[6] != 0:
            continue

        r = fitz.Rect(b[:4])

        if any(
            (r & tr).get_area() > 0.3 * max(r.get_area(), 1)
            for tr in rects
        ):
            continue

        items.append((b[1], b[4].strip()))

    for t, r in zip(found, rects):

        data = t.extract()

        if data and any(any(c for c in row) for row in data):
            items.append((r.y0, _md_table(data)))

    items.sort(key=lambda x: x[0])

    return (
        "\n\n".join(x[1] for x in items if x[1]),
        len(found)
    )


def parse_pdf(
    path: Path,
    opts: OcrOptions | None = None,
    force_ocr: bool = False,
    review_dir: Path | None = None,
    doc_id: str = "",
    ocr_lang: str | None = None
) -> list[Page]:
    """
    Parse PDF pages.

    Supports both:
        parse_pdf(pdf, opts=OcrOptions(...))
        parse_pdf(pdf, ocr_lang="eng")
    """

    opts = opts or OcrOptions()

    # Backward compatibility with older callers and evaluation tests.
    # Use replace() to avoid modifying an OcrOptions object supplied by
    # another part of the application.
    if ocr_lang:
        opts = replace(opts, lang=ocr_lang)

    pages: list[Page] = []

    with fitz.open(path) as doc:

        for i, page in enumerate(doc, start=1):

            text, n_tables = (
                ("", 0)
                if force_ocr
                else _text_with_tables(page)
            )

            pg = Page(
                number=i,
                text=text,
                method="text",
                n_tables=n_tables
            )

            reason = (
                "forced"
                if force_ocr
                else (
                    "scanned"
                    if len(text.strip()) < MIN_TEXT_CHARS
                    else (
                        "garbled_font"
                        if looks_garbled(text)
                        else ""
                    )
                )
            )

            if reason:

                res = ocr_pdf_page(page, opts)

                use_ocr = (
                    reason == "garbled_font"
                    or len(res.text.strip()) > len(text.strip())
                )

                if use_ocr and res.text.strip():

                    pg = Page(
                        number=i,
                        text=res.text,
                        method="ocr",
                        reason=reason,
                        conf=res.conf,
                        low_conf_numbers=(
                            res.low_conf_numbers
                            + [
                                f"{d.split('|')[0]}?{d.split('|')[1]}"
                                for d in res.number_disagreements
                            ]
                        ),
                        n_tables=res.n_tables
                    )

                    if review_dir and (
                        res.conf < 70 or pg.low_conf_numbers
                    ):

                        review_dir.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        page.get_pixmap(dpi=150).save(
                            str(
                                review_dir /
                                f"{doc_id or path.stem}_p{i}.png"
                            )
                        )

            if not pg.text.strip():
                pg.method = "empty"

            pages.append(pg)

    return pages


def parse_text_file(path: Path) -> list[Page]:
    """Parse .txt and .md files."""

    return [
        Page(
            number=1,
            text=path.read_text(
                encoding="utf-8",
                errors="ignore"
            ),
            method="text"
        )
    ]


def parse_file(path: Path, **kw) -> list[Page]:
    """Route files to the appropriate parser."""

    ext = path.suffix.lower()

    if ext == ".pdf":
        return parse_pdf(path, **kw)

    if ext in {".txt", ".md"}:
        return parse_text_file(path)

    raise ValueError(
        f"Unsupported file type: {path.name}"
    )
