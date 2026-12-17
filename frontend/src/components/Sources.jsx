export function SourceCard({ s, msgId, t, active }) {
  return (
    <li id={`src-${msgId}-${s.n}`} className={`source ${active ? "flash" : ""}`}>
      <div className="source-head">
        <span className="chip">[{s.n}]</span>
        <strong>{s.title}</strong>
        <span className="muted">· {t.page} {s.page}</span>
        {s.extraction === "ocr" && <span className="badge warn" title={t.scanned}>{t.scanned}</span>}
      </div>
      <p className="snippet" lang={/[\u0b80-\u0bff]/.test(s.snippet) ? "ta" : "en"}>{s.snippet}</p>
    </li>
  );
}

export function Sources({ groups, msgId, t, activeN }) {
  if (!groups.cited.length && !groups.others.length) return null;
  return (
    <section className="sources" aria-label={t.sources}>
      <h4>{t.sources}</h4>
      <ul>{groups.cited.map((s) => <SourceCard key={s.n} s={s} msgId={msgId} t={t} active={activeN === s.n} />)}</ul>
      {groups.others.length > 0 && (
        <details>
          <summary>{t.alsoConsidered} ({groups.others.length})</summary>
          <ul>{groups.others.map((s) => <SourceCard key={s.n} s={s} msgId={msgId} t={t} active={activeN === s.n} />)}</ul>
        </details>
      )}
    </section>
  );
}
