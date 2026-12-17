
"""Tamil/English OCR engine: preprocessing, candidate selection, table-aware page OCR."""

import logging
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from . import postprocess as post
from . import preprocess as pp
from . import tables as tb

log = logging.getLogger("ingestion.ocr")

try:
    import pytesseract

    pytesseract.get_tesseract_version()
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False


# OCR profiles and page segmentation modes.
MODES = {
    "fast": (("gray", 4),),
    "auto": (("gray", 4), ("gray", 6), ("sauvola", 6)),
    "thorough": (
        ("gray", 4),
        ("gray", 6),
        ("sauvola", 6),
        ("sauvola", 4),
        ("noisy", 6),
    ),
}


@dataclass
class OcrOptions:
    lang: str = "tam+eng"
    dpi: int = 400
    mode: str = "auto"
    candidates: tuple | None = None
    tessdata_dir: str = ""
    autoscale: bool = False
    preprocess: bool = True
    deskew: bool = True
    tables: bool = True
    postprocess: bool = True

    # Re-read numeric tokens and record disagreements.
    # Original OCR readings are always preserved.
    verify_numbers: bool = True

    band_px: int = 1100

    def cands(self) -> tuple:
        return self.candidates or MODES[self.mode]

    @classmethod
    def from_settings(cls, s) -> "OcrOptions":
        return cls(
            lang=s.ocr_lang,
            dpi=s.ocr_dpi,
            mode=s.ocr_mode,
            tessdata_dir=s.tessdata_dir,
            tables=s.ocr_tables,
        )


@dataclass
class OcrWord:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int


@dataclass
class OcrPageResult:
    text: str = ""
    conf: float = 0.0
    low_conf_numbers: list = field(default_factory=list)
    number_disagreements: list = field(default_factory=list)
    n_tables: int = 0
    config: str = ""
    dropped_lines: int = 0
    info: dict = field(default_factory=dict)


@dataclass
class _Raw:
    words: list
    lines: list
    conf: float
    n_chars: int
    disagreements: list = field(default_factory=list)


def _tess_config(psm: int, dpi: int, tessdata_dir: str) -> str:
    cfg = (
        f"--oem 1 --psm {psm} "
        f"-c preserve_interword_spaces=1 "
        f"-c user_defined_dpi={dpi}"
    )

    if tessdata_dir:
        cfg += f' --tessdata-dir "{tessdata_dir}"'

    return cfg


_NUM_TOKEN = re.compile(r"^[0-9][0-9.,/:\-()]*[0-9)]?$|^[0-9]$")
_DIGIT_WHITELIST = "0123456789.,/:-()"


def _reread_number(
    img: np.ndarray,
    w: "OcrWord",
    dpi: int,
    tessdata_dir: str,
) -> tuple[str, float]:
    """Read a numeric token using the English model as a second opinion."""

    pad = 8

    crop = img[
        max(0, w.top - pad): w.top + w.height + pad,
        max(0, w.left - pad): w.left + w.width + pad,
    ]

    if crop.size == 0:
        return "", 0.0

    crop = cv2.copyMakeBorder(
        crop,
        12,
        12,
        12,
        12,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    if crop.shape[0] < 70:
        crop = cv2.resize(
            crop,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC,
        )

    cfg = (
        _tess_config(7, dpi, tessdata_dir)
        + f" -c tessedit_char_whitelist={_DIGIT_WHITELIST}"
    )

    d = pytesseract.image_to_data(
        Image.fromarray(crop),
        lang="eng",
        config=cfg,
        output_type=pytesseract.Output.DICT,
    )

    best = ("", 0.0)

    for t, c in zip(d["text"], d["conf"]):
        t = t.strip()

        if t and float(c) > best[1]:
            best = (t, float(c))

    return best


def _run(
    img: np.ndarray,
    lang: str,
    psm: int,
    dpi: int,
    tessdata_dir: str,
    y_off: int = 0,
    verify: bool = False,
) -> _Raw:

    d = pytesseract.image_to_data(
        Image.fromarray(img),
        lang=lang,
        config=_tess_config(psm, dpi, tessdata_dir),
        output_type=pytesseract.Output.DICT,
    )

    words = []
    groups = {}
    order = []
    disagreements = []

    for i, t in enumerate(d["text"]):

        t = t.strip()
        conf = float(d["conf"][i])

        if not t or conf < 0:
            continue

        w = OcrWord(
            t,
            conf,
            d["left"][i],
            d["top"][i] + y_off,
            d["width"][i],
            d["height"][i],
        )

        # Numeric verification.
        # IMPORTANT:
        # Never automatically replace the original OCR reading.
        if (
            verify
            and _NUM_TOKEN.match(
                t.translate(post.TAMIL_DIGITS).rstrip(".,;:")
            )
            and sum(ch.isdigit() for ch in t) >= 2
        ):

            core = t.translate(post.TAMIL_DIGITS).rstrip(".,;:")

            alt, alt_conf = _reread_number(
                img,
                OcrWord(
                    t,
                    conf,
                    w.left,
                    d["top"][i],
                    w.width,
                    w.height,
                ),
                dpi,
                tessdata_dir,
            )

            alt_core = alt.strip(".,;:")

            # Record disagreements for manual verification.
            # Preserve the original OCR text.
            if alt_core and alt_core != core:
                disagreements.append(
                    f"{core}|{alt_core}"
                )

        words.append(w)

        key = (
            d["block_num"][i],
            d["par_num"][i],
            d["line_num"][i],
        )

        if key not in groups:
            groups[key] = []
            order.append(key)

        groups[key].append(w)

    # Build OCR lines.
    lines = []
    para_ids = {}

    for key in order:

        ws = groups[key]

        para = para_ids.setdefault(
            key[:2],
            len(para_ids),
        )

        tot = sum(len(w.text) for w in ws)

        conf = (
            sum(w.conf * len(w.text) for w in ws)
            / max(tot, 1)
        )

        lines.append(
            post.Line(
                top=min(w.top for w in ws),
                text=" ".join(w.text for w in ws),
                conf=conf,
                para=para,
            )
        )

    tot = sum(len(w.text) for w in words)

    mean = (
        sum(w.conf * len(w.text) for w in words) / tot
        if tot
        else 0.0
    )

    return _Raw(
        words,
        lines,
        mean,
        tot,
        disagreements,
    )


def _garbage_ratio(raw: _Raw) -> float:

    text = "".join(w.text for w in raw.words)

    if not text:
        return 1.0

    ok = sum(
        1
        for c in text
        if (
            c.isascii()
            or "\u0b80" <= c <= "\u0bff"
            or c in "₹–—‘’“”"
        )
    )

    return 1 - ok / len(text)


def _densest_band(
    img: np.ndarray,
    band_px: int,
) -> tuple[int, int]:

    H = img.shape[0]

    if H <= band_px * 1.3:
        return 0, H

    ink = (img < 128).sum(axis=1).astype(np.float64)

    csum = np.concatenate([
        [0],
        np.cumsum(ink),
    ])

    sums = csum[band_px:] - csum[:-band_px]

    y0 = int(np.argmax(sums))

    return y0, y0 + band_px


def _select_candidate(
    body: np.ndarray,
    opts: OcrOptions,
) -> tuple[str, int]:

    cands = opts.cands()

    if len(cands) == 1:
        return cands[0]

    y0, y1 = _densest_band(body, opts.band_px)

    band = body[y0:y1]

    profiles = {}
    results = {}

    for prof, psm in cands:

        if prof not in profiles:
            profiles[prof] = pp.apply_profile(
                band,
                prof,
            )

        results[(prof, psm)] = _run(
            profiles[prof],
            opts.lang,
            psm,
            opts.dpi,
            opts.tessdata_dir,
        )

    max_chars = max(
        r.n_chars for r in results.values()
    ) or 1

    def score(r: _Raw) -> float:

        if r.conf < 35:
            return 0.0

        return (
            r.conf
            * (1 - 2 * _garbage_ratio(r))
            * (r.n_chars / max_chars)
        )

    best = max(
        results,
        key=lambda k: score(results[k]),
    )

    log.debug(
        "OCR candidates: %s -> %s",
        {
            k: round(score(v), 1)
            for k, v in results.items()
        },
        best,
    )

    return best


def _ocr_table(
    table: tb.TableRegion,
    clean: np.ndarray,
    profile: str,
    opts: OcrOptions,
) -> tuple[str, list, list, list]:

    grid = tb.cells_to_grid(table.cells)

    rows_text = []
    words_all = []
    confs = []
    disagree = []

    for row in grid:

        out = []

        for (x, y, w, h) in row:

            crop = clean[
                y + 3: y + h - 3,
                x + 3: x + w - 3,
            ]

            if crop.size == 0:
                out.append("")
                continue

            crop = cv2.copyMakeBorder(
                crop,
                8,
                8,
                8,
                8,
                cv2.BORDER_CONSTANT,
                value=255,
            )

            if crop.shape[0] < 60:
                crop = cv2.resize(
                    crop,
                    None,
                    fx=2,
                    fy=2,
                    interpolation=cv2.INTER_CUBIC,
                )

            crop = pp.apply_profile(
                crop,
                profile,
            )

            psm = 7 if crop.shape[0] < 110 else 6

            raw = _run(
                crop,
                opts.lang,
                psm,
                opts.dpi,
                opts.tessdata_dir,
                verify=opts.verify_numbers and opts.postprocess,
            )

            text = " ".join(
                ln.text for ln in raw.lines
            )

            disagree += raw.disagreements

            if opts.postprocess:
                text = post.fix_numbers(
                    post.normalize_digits(text)
                )

            out.append(text)

            words_all += raw.words

            if raw.n_chars:
                confs.append(raw.conf)

        rows_text.append(out)

    return (
        tb.grid_to_markdown(rows_text),
        words_all,
        confs,
        disagree,
    )


def ocr_image(
    img: np.ndarray,
    opts: OcrOptions | None = None,
) -> OcrPageResult:

    opts = opts or OcrOptions()

    if not OCR_AVAILABLE:
        log.warning(
            "Tesseract not available; skipping OCR"
        )
        return OcrPageResult()

    gray = pp.to_gray(img)

    base, info = pp.make_base(
        gray,
        autoscale=opts.autoscale,
        preprocess=opts.preprocess,
        deskew=opts.deskew,
    )

    tables = []
    mask = None
    body = base

    if opts.tables:

        tables, mask = tb.detect_tables(base)

        if tables:

            body = base.copy()

            for t in tables:

                body[
                    max(0, t.y - 3): t.y + t.h + 3,
                    max(0, t.x - 3): t.x + t.w + 3,
                ] = 255

    # Avoid OCR hallucinations on blank areas.
    has_body = (
        (body < 128).sum()
        > 0.0004 * body.size
    )

    if has_body:

        prof, psm = _select_candidate(
            body,
            opts,
        )

        raw = _run(
            pp.apply_profile(body, prof),
            opts.lang,
            psm,
            opts.dpi,
            opts.tessdata_dir,
            verify=opts.verify_numbers and opts.postprocess,
        )

    else:

        prof, psm = opts.cands()[0]

        raw = _Raw(
            [],
            [],
            0.0,
            0,
        )

    lines = raw.lines
    dropped = 0

    if opts.postprocess:
        lines, dropped = post.postprocess_lines(lines)

    words = list(raw.words)
    disagreements = list(raw.disagreements)

    confs = (
        [raw.conf]
        if raw.n_chars
        else []
    )

    items = [
        (ln.top, ln.para, ln.text)
        for ln in lines
    ]

    if tables:

        clean = base.copy()
        clean[mask > 0] = 255

        for i, t in enumerate(tables):

            md, tw, tc, td = _ocr_table(
                t,
                clean,
                prof,
                opts,
            )

            disagreements += td

            items.append(
                (t.y, 10_000 + i, md)
            )

            words += tw
            confs += tc

    items.sort(
        key=lambda x: x[0]
    )

    out = []
    last_para = None

    for _, para, text in items:

        if (
            last_para is not None
            and para != last_para
        ):
            out.append("")

        out.append(text)
        last_para = para

    return OcrPageResult(
        text="\n".join(out).strip(),
        conf=(
            round(float(np.mean(confs)), 1)
            if confs
            else 0.0
        ),
        low_conf_numbers=(
            post.low_conf_numbers(words)
            if opts.postprocess
            else []
        ),
        number_disagreements=disagreements,
        n_tables=len(tables),
        config=f"{prof}/psm{psm}",
        dropped_lines=dropped,
        info=info,
    )


def ocr_pdf_page(
    page,
    opts: OcrOptions | None = None,
) -> OcrPageResult:
    """Render a PyMuPDF page at opts.dpi and OCR it."""

    import fitz

    opts = opts or OcrOptions()

    pix = page.get_pixmap(
        dpi=opts.dpi,
        colorspace=fitz.csGRAY,
    )

    img = np.frombuffer(
        pix.samples,
        dtype=np.uint8,
    ).reshape(
        pix.height,
        pix.stride,
    )[:, :pix.width]

    return ocr_image(
        np.ascontiguousarray(img),
        opts,
    )
