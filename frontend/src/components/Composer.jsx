import { useCallback, useRef } from "react";
import { useRecorder } from "../hooks.js";

export function Composer({ value, setValue, onSend, busy, onStop, t, voiceLang, onToast }) {
  const ref = useRef(null);
  const onText = useCallback((txt) => { setValue((v) => (v ? `${v} ${txt}` : txt)); ref.current?.focus(); }, [setValue]);
  const onError = useCallback(() => onToast(t.micError), [onToast, t]);
  const rec = useRecorder({ language: voiceLang, onText, onError });
  const micLabel = rec.state === "recording" ? t.recording : rec.state === "transcribing" ? t.transcribing : t.mic;

  return (
    <form className="composer" onSubmit={(e) => { e.preventDefault(); onSend(value); }}>
      <textarea
        ref={ref}
        value={value}
        rows={2}
        placeholder={t.placeholder}
        aria-label={t.placeholder}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); onSend(value); } }}
      />
      <div className="composer-buttons">
        {rec.supported && (
          <button type="button" className={`mic ${rec.state}`} onClick={rec.toggle} disabled={rec.state === "transcribing"} aria-label={micLabel} title={micLabel}>
            {rec.state === "recording" ? "⏹" : "🎤"}
          </button>
        )}
        {busy
          ? <button type="button" className="primary stop" onClick={onStop}>{t.stop}</button>
          : <button type="submit" className="primary" disabled={!value.trim()}>{t.send}</button>}
      </div>
      {rec.state !== "idle" && <div className="muted small status-line">{micLabel}</div>}
    </form>
  );
}
