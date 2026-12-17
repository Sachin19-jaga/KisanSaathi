# Phase 6: web UI (React) with local voice input

Free and local: React app served by your API container, speech-to-text by local Whisper (faster-whisper), speech output by the
browser's own text-to-speech. No external services.

## Install
1. Unzip the overlay into the project root.
2. `python scripts/apply_phase6_patch.py` (idempotent: mounts the UI in `api/main.py`, adds `faster-whisper` and `python-multipart` to
   requirements, adds Makefile targets).
3. `docker compose up -d --build`, then open **http://localhost:8000/app/**
The UI ships pre-built in `frontend/dist`, so Node is not needed to run it.

## Features
- Tamil / English interface (EN | தமிழ் toggle); ask in either language. Large-text option for readability.
- Answers with clickable citation numbers that jump to and highlight the source card (document, page, snippet, "scanned page" badge).
- Cited sources first, other retrieved passages under "Also considered".
- Banners for the OCR warning and "verify on the official portal"; sentences the attribution step could not support are listed.
- **"How this answer was found"** panel: scheme recognised by the graph, which relation you asked about (documents / eligibility / amount /
  department / beneficiaries), and the graph facts with their evidence quote and page (from `/graph/link`).
- While a slow answer is generated: elapsed timer, Stop button, and the recognised scheme appears immediately.
- Voice: tap the mic, speak, the text appears in the box for you to correct before sending (`POST /transcribe`, local Whisper).
- Listen button (browser text-to-speech). Thumbs up/down saved to `data/feedback/feedback.jsonl` (useful extra evaluation data).
- Search-method selector (hybrid+graph, hybrid+reranker, ...), number of passages, technical details view, clear chat.
- Chat history is kept in the browser (localStorage); nothing is sent anywhere except your own API.

## Voice setup
- First use downloads the Whisper model (`small`, ~0.5 GB) into the model cache volume. Pre-download with `make whisper-warm`.
- For better Tamil, set `WHISPER_MODEL=medium` in `.env` (about 1.5 GB RAM, slower), then `make whisper-warm` again.
- The browser only allows the microphone on `localhost` or HTTPS. Opening the UI from a phone via `http://<PC-IP>:8000/app/` works for text
  but not voice.
- Tamil speech output needs a Tamil voice on the device (Windows: add the Tamil language pack/voice; Android/Chrome usually has one).
  If none exists the Listen button says so.

## Develop the UI
`make ui-dev` (hot reload at http://localhost:5173, proxies to the API), `make ui-build` (rebuilds `frontend/dist` in a Node container),
`make ui-test` (14 tests), `make test-ui-api` (5 backend tests).

## Caveats
- Tested with jsdom component tests against a mocked API, plus the production build served by the real FastAPI app. **Not tested in a real
  browser, with a real microphone, or with real Whisper** (no browser or model downloads in the build environment).
- The Tamil interface text was written by me and not reviewed by a native speaker; please read through `frontend/src/i18n.js` and fix any wording.
- Answers are not streamed (the API returns the full answer at once); the UI shows progress instead. Streaming would need changes to the
  generation pipeline.
- No login and no HTTPS: fine for local use, not for exposing to the internet.
