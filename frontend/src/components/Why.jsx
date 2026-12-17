const PRETTY = { pm_kisan: "PM-KISAN", pmfby: "PMFBY", kcc: "Kisan Credit Card" };
export const prettyScheme = (id) => PRETTY[id] || id;

export function Why({ link, mode, t, open }) {
  const schemes = link?.schemes || [];
  const facts = (link?.facts || []).slice(0, 6);
  const asked = (link?.relations_asked || []).map((r) => t.relation[r] || r);
  return (
    <details className="why" open={open}>
      <summary>{t.why}</summary>
      <p>
        <strong>{t.scheme}:</strong>{" "}
        {schemes.length ? schemes.map((s) => <span key={s} className="chip">{prettyScheme(s)}</span>) : <span className="muted">{t.noScheme}</span>}
      </p>
      {asked.length > 0 && <p><strong>{t.asked}:</strong> {asked.join(", ")}</p>}
      {facts.length > 0 && (
        <>
          <p><strong>{t.facts}:</strong></p>
          <ul className="facts">
            {facts.map((f, i) => (
              <li key={i}>
                <span className="chip alt">{t.relation[f.rel] || f.rel}</span> {f.object}
                <span className="muted"> · {t.page} {f.page}</span>
                <blockquote>{f.evidence}</blockquote>
              </li>
            ))}
          </ul>
        </>
      )}
      <p className="muted small">{mode}</p>
    </details>
  );
}
