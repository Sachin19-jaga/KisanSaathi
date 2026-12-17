import io
import json
import os
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from ingestion.chunk import chunk_text
from ingestion.lang import detect_language
from ingestion.ocr import OCR_AVAILABLE
from ingestion.parse import parse_pdf

EN = (
    "PM-KISAN provides income support of Rs 6000 per year to eligible farmer families. "
    "The amount is paid in three equal instalments directly to the bank account. "
) * 2
TA = "விவசாயிகளுக்கு ஆண்டுக்கு ஆறாயிரம் ரூபாய் நிதி உதவி வழங்கப்படுகிறது. " * 30


def make_pdf(path: Path, scanned_page: bool = False) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 750), EN * 3, fontsize=11)
    if scanned_page:
        img = Image.new("RGB", (1600, 400), "white")
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=48)
        d.text((40, 120), "Crop insurance premium is 2 percent", fill="black", font=font)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        p2 = doc.new_page()
        p2.insert_image(fitz.Rect(40, 40, 560, 170), stream=buf.getvalue())
    doc.save(path)


def test_language_detection():
    assert detect_language(EN) == "en"
    assert detect_language(TA) == "ta"
    assert detect_language(EN + TA[:200]) in {"mixed", "en", "ta"}


def test_chunking_overlap_and_size():
    chunks = chunk_text(EN * 10, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 700 for c in chunks)


def test_tamil_chunks_keep_unicode_intact():
    chunks = chunk_text(TA, size=400, overlap=60)
    assert len(chunks) > 1
    assert all(detect_language(c) == "ta" for c in chunks)


def test_parse_text_pdf(tmp_path):
    pdf = tmp_path / "t.pdf"
    make_pdf(pdf)
    pages = parse_pdf(pdf)
    assert pages[0].method == "text" and "PM-KISAN" in pages[0].text


@pytest.mark.skipif(not OCR_AVAILABLE, reason="tesseract not installed")
def test_scanned_page_uses_ocr(tmp_path):
    pdf = tmp_path / "s.pdf"
    make_pdf(pdf, scanned_page=True)
    pages = parse_pdf(pdf, ocr_lang="eng")
    assert pages[1].method == "ocr"
    assert "insurance" in pages[1].text.lower()


def test_end_to_end(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    make_pdf(data / "raw" / "PM_KISAN Guidelines.pdf")
    monkeypatch.setenv("DATA_DIR", str(data))
    from config import get_settings

    get_settings.cache_clear()
    import sys

    from ingestion import run

    monkeypatch.setattr(sys, "argv", ["run"])
    run.main()
    rows = [json.loads(l) for l in (data / "processed" / "chunks.jsonl").open(encoding="utf-8")]
    assert rows and rows[0]["doc_id"] == "pm_kisan_guidelines" and rows[0]["page"] == 1
    assert (data / "sources.csv").read_text().count("pm_kisan_guidelines") == 1
    get_settings.cache_clear()
