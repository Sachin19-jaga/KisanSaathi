import { useCallback, useEffect, useRef, useState } from "react";
import { transcribe } from "./api.js";
import { stripCitations } from "./lib/text.js";

export function usePersisted(key, initial) {
  const [value, setValue] = useState(() => {
    try { const raw = localStorage.getItem(key); return raw ? JSON.parse(raw) : initial; } catch { return initial; }
  });
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full or blocked */ } }, [key, value]);
  return [value, setValue];
}

export function useElapsed(startedAt, active) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!active) return undefined;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [active]);
  return Math.max(0, (now - startedAt) / 1000);
}

/** Record from the microphone, send to the local Whisper endpoint, hand the text back for editing. */
export function useRecorder({ language, onText, onError }) {
  const [state, setState] = useState("idle"); // idle | recording | transcribing
  const recorder = useRef(null);
  const chunks = useRef([]);
  const supported = typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined";

  const toggle = useCallback(async () => {
    if (state === "recording") { recorder.current?.stop(); return; }
    if (state !== "idle") return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : undefined;
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      chunks.current = [];
      rec.ondataavailable = (e) => { if (e.data.size) chunks.current.push(e.data); };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        setState("transcribing");
        try {
          const out = await transcribe(new Blob(chunks.current, { type: rec.mimeType || "audio/webm" }), language);
          if (out.text) onText(out.text);
        } catch { onError(); } finally { setState("idle"); }
      };
      recorder.current = rec;
      rec.start();
      setState("recording");
    } catch { onError(); setState("idle"); }
  }, [state, language, onText, onError]);

  return { state, toggle, supported };
}

/** Browser text-to-speech (free, offline where the OS has the voice). Returns false if no voice exists. */
export function speak(text, lang) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return false;
  const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith(lang));
  if (!voice && lang === "ta") return false;
  const u = new SpeechSynthesisUtterance(stripCitations(text));
  u.lang = voice?.lang || (lang === "ta" ? "ta-IN" : "en-IN");
  if (voice) u.voice = voice;
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
  return true;
}
