// Pure helpers (unit-tested in text.test.js)
export const CITE_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

/** "Pays Rs 6,000 [1][2]." -> [{type:'text',value:'Pays Rs 6,000 '},{type:'cite',nums:[1]},{type:'cite',nums:[2]},{type:'text',value:'.'}] */
export function splitCitations(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(CITE_RE)) {
    if (m.index > last) out.push({ type: "text", value: text.slice(last, m.index) });
    out.push({ type: "cite", nums: m[1].split(",").map((x) => parseInt(x.trim(), 10)) });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ type: "text", value: text.slice(last) });
  return out;
}

export const stripCitations = (t) => t.replace(/\s*\[\d+(?:\s*,\s*\d+)*\]/g, "").trim();

export function tamilRatio(t) {
  const letters = [...t].filter((c) => /\p{L}/u.test(c));
  if (!letters.length) return 0;
  return letters.filter((c) => c >= "\u0b80" && c <= "\u0bff").length / letters.length;
}
export const detectLang = (t) => (tamilRatio(t) > 0.3 ? "ta" : "en");

/** Split the sources of an /ask response into the ones the answer cites and the rest. */
export function groupSources(res) {
  const cited = new Set((res.citations || []).map((c) => c.n));
  const all = res.sources || [];
  return { cited: all.filter((s) => cited.has(s.n)), others: all.filter((s) => !cited.has(s.n)) };
}

/** Sentences the attribution step could not support with any retrieved passage. */
export const weakSentences = (res) => (res.attribution || []).filter((a) => a.weak).map((a) => a.sentence);

export function friendlyError(err, t) {
  if (err?.name === "AbortError") return t.cancelled;
  if (err?.status === 503) return t.errLlm;
  if (err?.status === 409) return t.errNoDocs;
  if (err?.status === 422) return t.errBad;
  return t.errNetwork;
}

export function formatSeconds(s) {
  return s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}
