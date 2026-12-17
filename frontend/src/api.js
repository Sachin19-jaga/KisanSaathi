async function json(res) {
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { /* no body */ }
    const err = new Error(detail || res.statusText);
    err.status = res.status;
    throw err;
  }
  return res.json();
}
const post = (url, body, signal) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }).then(json);

export const ask = (body, signal) => post("/ask", body, signal);
export const link = (q, signal) => fetch(`/graph/link?q=${encodeURIComponent(q)}`, { signal }).then(json);
export const health = () => fetch("/health").then(json);
export const feedback = (body) => post("/feedback", body);
export function transcribe(blob, language) {
  const f = new FormData();
  f.append("file", blob, "speech.webm");
  if (language) f.append("language", language);
  return fetch("/transcribe", { method: "POST", body: f }).then(json);
}
