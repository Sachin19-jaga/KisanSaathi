"""Phase 1 pipeline.

Usage (inside the api container or locally):
    python -m ingestion.run                  # process every file in data/raw
    python -m ingestion.run --only pmkisan   # only docs whose id contains 'pmkisan'
    python -m ingestion.run --force-ocr      # OCR every page (testing scanned docs)
    python -m ingestion.run --workers 2      # parse documents in parallel

Reads data/sources.csv (auto-adds a row for any new file in data/raw), writes:
    data/processed/chunks.jsonl        all chunks (with OCR confidence / review flags)
    data/processed/ingest_report.csv   per-document summary
    data/processed/ocr_review.csv      pages whose numbers/text must be verified by a human
    data/processed/ocr_review/*.png    images of those pages (compare against the extracted text)
"""
import argparse
import csv
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from config import get_settings
from ingestion.chunk import chunk_document
from ingestion.clean import remove_headers_footers
from ingestion.lang import tamil_ratio
from ingestion.ocr import OcrOptions
from ingestion.parse import parse_file

log = logging.getLogger("ingestion")
FIELDS = ["id", "title", "issuer", "language", "url", "local_file", "doc_type", "date_published", "notes"]
SUPPORTED = {".pdf", ".txt", ".md"}


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] or "doc"


def load_sources(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("id")]


def save_sources(csv_path: Path, rows: list[dict]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def sync_sources(raw_dir: Path, csv_path: Path) -> list[dict]:
    """Make sure every file in data/raw has a row in sources.csv."""
    rows = load_sources(csv_path)
    known = {r["local_file"] for r in rows}
    ids = {r["id"] for r in rows}
    for f in sorted(raw_dir.iterdir()):
        if f.suffix.lower() not in SUPPORTED or f.name in known:
            continue
        base, n = slugify(f.stem), 1
        doc_id = base
        while doc_id in ids:
            n += 1
            doc_id = f"{base}_{n}"
        ids.add(doc_id)
        rows.append({"id": doc_id, "title": f.stem.replace("_", " "), "local_file": f.name})
        log.info("Registered new source: %s -> %s", f.name, doc_id)
    save_sources(csv_path, rows)
    return rows


def process_doc(job: tuple):
    """Runs in a worker process: parse (+OCR) one document and chunk it."""
    meta, path, force_ocr, review_dir = job
    try:
        opts = OcrOptions.from_settings(get_settings())
        if path.suffix.lower() == ".pdf":
            pages = parse_file(path, opts=opts, force_ocr=force_ocr, review_dir=review_dir, doc_id=meta["id"])
        else:
            pages = parse_file(path)
        pages = remove_headers_footers(pages)
        return meta, path, pages, chunk_document(pages, meta), None
    except Exception as e:  # keep going with the other documents
        return meta, path, [], [], f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring filter on doc id")
    ap.add_argument("--force-ocr", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    logging.basicConfig(level="INFO", format="%(levelname)s %(message)s")
    data_dir = Path(get_settings().data_dir)
    raw_dir, out_dir = data_dir / "raw", data_dir / "processed"
    review_dir = out_dir / "ocr_review"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = sync_sources(raw_dir, data_dir / "sources.csv")
    if args.only:
        sources = [s for s in sources if args.only in s["id"]]
    jobs = []
    for meta in sources:
        path = raw_dir / meta["local_file"]
        if path.exists():
            jobs.append((meta, path, args.force_ocr, review_dir))
        else:
            log.warning("Missing file for %s: %s", meta["id"], path)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(process_doc, jobs))
    else:
        results = map(process_doc, jobs)

    report, review, total_chunks = [], [], 0
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as out:
        for meta, path, pages, chunks, err in results:
            if err:
                log.error("Failed to process %s: %s", path.name, err)
                continue
            for c in chunks:
                out.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            total_chunks += len(chunks)

            ocr_pages = [p for p in pages if p.method == "ocr"]
            confs = [p.conf for p in ocr_pages if p.conf is not None]
            flagged = [p for p in ocr_pages if p.low_conf_numbers or (p.conf or 100) < 70]
            for p in flagged:
                review.append({"doc_id": meta["id"], "page": p.number, "ocr_conf": p.conf,
                               "numbers_to_verify": ";".join(p.low_conf_numbers),
                               "page_image": f"ocr_review/{meta['id']}_p{p.number}.png"})
            full = " ".join(p.text for p in pages)
            report.append({
                "doc_id": meta["id"], "file": path.name, "pages": len(pages),
                "ocr_pages": len(ocr_pages),
                "garbled_font_pages": sum(p.reason == "garbled_font" for p in ocr_pages),
                "empty_pages": sum(p.method == "empty" for p in pages),
                "tables": sum(p.n_tables for p in pages),
                "avg_ocr_conf": round(sum(confs) / len(confs), 1) if confs else "",
                "review_pages": len(flagged),
                "chunks": len(chunks),
                "avg_chunk_chars": round(sum(c.n_chars for c in chunks) / len(chunks)) if chunks else 0,
                "tamil_ratio": round(tamil_ratio(full), 2),
            })
            log.info("%-36s pages=%-3d chunks=%-4d ocr=%-3d review=%d", meta["id"], len(pages), len(chunks),
                     len(ocr_pages), len(flagged))

    for name, rows in (("ingest_report.csv", report), ("ocr_review.csv", review)):
        if rows:
            with (out_dir / name).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
    log.info("Done: %d documents, %d chunks, %d pages need review -> %s", len(report), total_chunks, len(review),
             out_dir)


if __name__ == "__main__":
    main()
