
import io
import logging

import fitz
import pytesseract

from PIL import Image, ImageOps, ImageFilter, ImageEnhance

log = logging.getLogger("ingestion.ocr")

try:
    pytesseract.get_tesseract_version()
    OCR_AVAILABLE = True
except Exception as exc:
    log.warning("Tesseract is unavailable: %s", exc)
    OCR_AVAILABLE = False


def preprocess_image(img: Image.Image) -> Image.Image:
    """
    Preprocess scanned PDF images to improve Tamil and English OCR.
    """

    # Convert to grayscale
    img = ImageOps.grayscale(img)

    # Improve contrast
    img = ImageOps.autocontrast(img, cutoff=1)

    # Remove small image noise
    img = img.filter(ImageFilter.MedianFilter(size=3))

    # Improve sharpness
    img = ImageEnhance.Sharpness(img).enhance(1.5)

    # Upscale image for better character recognition
    width, height = img.size

    img = img.resize(
        (width * 2, height * 2),
        Image.Resampling.LANCZOS
    )

    return img


def ocr_page(
    page: "fitz.Page",
    lang: str = "tam+eng",
    dpi: int = 300
) -> str:

    """
    Render PDF page, preprocess image and extract Tamil/English text.
    Returns empty string if OCR is unavailable.
    """

    if not OCR_AVAILABLE:
        log.warning("Tesseract not available; skipping OCR")
        return ""

    try:
        # Render PDF page as grayscale image
        pix = page.get_pixmap(
            dpi=dpi,
            colorspace=fitz.csGRAY,
            alpha=False
        )

        # Convert rendered page into PIL image
        img = Image.open(
            io.BytesIO(pix.tobytes("png"))
        )

        # Apply preprocessing
        img = preprocess_image(img)

        # OCR configuration
        config = (
            "--oem 1 "
            "--psm 6 "
            "-c preserve_interword_spaces=1"
        )

        # Extract Tamil and English text
        text = pytesseract.image_to_string(
            img,
            lang=lang,
            config=config
        )

        return text.strip()

    except Exception:
        log.exception("OCR failed on PDF page")
        return ""
