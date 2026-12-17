"""Print random chunks for the manual quality check (Phase 1 'done when').
Usage: python scripts/sample_chunks.py [N] [--lang ta|en] [--ocr]"""
import json
import random
import sys
from pathlib import Path

args = sys.argv[1:]
n = int(args[0]) if args and args[0].isdigit() else 20
lang = args[args.index("--lang") + 1] if "--lang" in args else None
only_ocr = "--ocr" in args

path = Path("data/processed/chunks.jsonl")
chunks = [json.loads(l) for l in path.open(encoding="utf-8")]
if lang:
    chunks = [c for c in chunks if c["language"] == lang]
if only_ocr:
    chunks = [c for c in chunks if c["extraction"] == "ocr"]

for c in random.sample(chunks, min(n, len(chunks))):
    print(f"\n--- {c['chunk_id']} | {c['title']} | p{c['page']} | {c['language']} | {c['extraction']} ---")
    print(c["text"][:600])
print(f"\n[{len(chunks)} chunks matched filter]")
