import { useState } from "react";
import { feedback } from "../api.js";
import { speak, useElapsed } from "../hooks.js";
import { formatSeconds, groupSources, splitCitations, weakSentences } from "../lib/text.js";
import { Sources } from "./Sources.jsx";
import { prettyScheme, Why } from "./Why.jsx";

function AnswerText({ text, onCite, lang }) {
  return (
    <p className="answer-text" lang={lang}>
      {splitCitations(text).map((p, i) =>
        p.type === "text" ? <span key={i}>{p.value}</span> : (
          <button key={i} className="cite" onClick={() => onCite(p.nums[0])} aria-label={`source ${p.nums.join(", ")}`}>{p.nums.join(",")}</button>
        ))}
    </p>
  );
}

export function Pending({ msg, t, onCancel }) {
  const secs = useElapsed(msg.startedAt, true);
  const schemes = msg.link?.schemes || [];
  return (
    <div className="bubble assistant pending" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <div>
        <div>{t.thinking} <span className="muted">({formatSeconds(secs)} {t.seconds})</span></div>
        {schemes.length > 0 && <div className="muted small">{t.scheme}: {schemes.map(prettyScheme).join(", ")}</div>}
      </div>
      <button className="ghost" onClick={onCancel}>{t.stop}</button>
    </div>
  );
}

export function AssistantMessage({ msg, t, uiLang, debug, onToast }) {
  const [activeN, setActiveN] = useState(null);
  const [rated, setRated] = useState(0);
  const res = msg.res;
  const groups = groupSources(res);
  const weak = weakSentences(res);
  const lang = res.language || uiLang;

  const cite = (n) => {
    setActiveN(n);
    document.getElementById(`src-${msg.id}-${n}`)?.scrollIntoView?.({ behavior: "smooth", block: "center" });
    setTimeout(() => setActiveN(null), 1800);
  };
  const rate = async (rating) => {
    setRated(rating);
    try { await feedback({ question: msg.question, answer: res.answer, rating, mode: msg.mode, citations: res.citations || [] }); onToast(t.thanks); } catch { /* best effort */ }
  };

  return (
    <div className={`bubble assistant ${res.found ? "" : "notfound"}`}>
      <AnswerText text={res.answer} onCite={cite} lang={lang} />
      {weak.length > 0 && (
        <div className="banner caution">
          <strong>{t.unsupported}</strong>
          <ul>{weak.map((s, i) => <li key={i}>{s}</li>)}</ul>
        </div>
      )}
      {(res.notes || []).map((n, i) => <div key={i} className="banner">{n}</div>)}
      <Sources groups={groups} msgId={msg.id} t={t} activeN={activeN} />
      <Why link={msg.link} mode={msg.mode} t={t} open={false} />
      <div className="actions">
        <button className="ghost" onClick={() => { if (!speak(res.answer, lang)) onToast(t.noVoice); }}>🔊 {t.listen}</button>
        <button className={`ghost ${rated === 1 ? "on" : ""}`} disabled={rated !== 0} onClick={() => rate(1)} aria-label={t.helpful}>👍 {t.helpful}</button>
        <button className={`ghost ${rated === -1 ? "on" : ""}`} disabled={rated !== 0} onClick={() => rate(-1)} aria-label={t.notHelpful}>👎 {t.notHelpful}</button>
      </div>
      {debug && (
        <pre className="debug">{JSON.stringify({ mode: res.mode, timing: res.timing, found: res.found, citation_ok: res.citation_ok,
          citation_retry: res.citation_retry, attribution: res.attribution }, null, 1)}</pre>
      )}
    </div>
  );
}
