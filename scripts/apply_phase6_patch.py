"""Idempotent Phase 6 patch: serve the UI from the API, add voice/feedback routes, requirements, Makefile.
    python scripts/apply_phase6_patch.py && docker compose up -d --build"""
import re
from pathlib import Path

todo = []


def rw(path, fn, create=False):
    p = Path(path)
    if not p.exists():
        if create:
            p.write_text(fn(""), encoding="utf-8")
            print("created  " + path)
        else:
            todo.append(f"{path} not found")
        return
    old = p.read_text(encoding="utf-8")
    new = fn(old)
    print(("patched  " if new != old else "ok       ") + path)
    if new != old:
        p.write_text(new, encoding="utf-8")


def patch_main(t):
    if "ui_routes" in t:
        return t
    t2 = re.sub(r"(from api\.graphrag_routes import router as graphrag_router\n)",
                r"\1from api.ui_routes import mount_ui, router as ui_router\n", t, count=1)
    t2 = re.sub(r"(app\.include_router\(graphrag_router\)\n)", r"\1app.include_router(ui_router)\nmount_ui(app)  # serves frontend/dist at /app/ when built\n", t2, count=1)
    if "mount_ui(app)" not in t2 or "from api.ui_routes" not in t2:
        todo.append("api/main.py: add `from api.ui_routes import mount_ui, router as ui_router`, `app.include_router(ui_router)` and `mount_ui(app)` after the other routers")
        return t
    return t2


def patch_requirements(t):
    for line, key in (("faster-whisper==1.1.0", "faster-whisper"), ("python-multipart==0.0.20", "python-multipart")):
        if key not in t:
            t = t.rstrip("\n") + "\n" + line + "\n"
    return t


def patch_gitignore(t):
    return t if "node_modules" in t else t.rstrip("\n") + "\nfrontend/node_modules/\nfrontend/.vite/\n"


NODE = 'docker run --rm -v "$(CURDIR)/frontend":/app -w /app node:20-alpine'
MAKE = (
    "\n# ---- Phase 6: web UI ----\n"
    "ui-build:\n\t" + NODE + " sh -c \"npm ci && npm run build\"\n\n"
    "ui-test:\n\t" + NODE + " sh -c \"npm ci && npm test\"\n\n"
    "# live-reload dev server on http://localhost:5173 (proxies the API on :8000)\n"
    "ui-dev:\n\tdocker run --rm -it -p 5173:5173 -e API_URL=http://host.docker.internal:8000 --add-host=host.docker.internal:host-gateway "
    "-v \"$(CURDIR)/frontend\":/app -w /app node:20-alpine sh -c \"npm ci && npm run dev -- --host\"\n\n"
    "whisper-warm:\n\tdocker compose exec api python -c \"from api.ui_routes import _get_whisper; _get_whisper(); print('whisper model ready')\"\n\n"
    "test-ui-api:\n\tdocker compose exec api pytest -q eval/test_ui_api.py\n\n"
    "ui-open:\n\t@echo Open http://localhost:8000/app/\n"
)

rw("api/main.py", patch_main)
rw("requirements.txt", patch_requirements)
rw(".gitignore", patch_gitignore, create=True)
rw("Makefile", lambda t: t if "ui-build" in t else t.rstrip("\n") + "\n" + MAKE)
print("\nManual steps needed:\n - " + "\n - ".join(todo) if todo else "\nAll patches applied.")
