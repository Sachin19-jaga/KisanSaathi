import { useCallback, useEffect, useRef, useState } from "react";
import { ask, health, link } from "./api.js";
import { AssistantMessage, Pending } from "./components/Message.jsx";
import { Composer } from "./components/Composer.jsx";
import { Settings } from "./components/Settings.jsx";
import { EXAMPLES, STRINGS } from "./i18n.js";
import { usePersisted } from "./hooks.js";
import { friendlyError } from "./lib/text.js";

const DEFAULTS = { uiLang: "en", mode: "hybrid_graph", k: 5, size: "m", debug: false };
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()));

export default function App() {
  const [settings, setSettings] = usePersisted("ks.settings", DEFAULTS);
  const [stored, setStored] = usePersisted("ks.messages", []);
  const [messages, setMessages] = useState(() => stored.filter((m) => m.status !== "pending"));
  const [draft, setDraft] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [toast, setToast] = useState("");
  const [ok, setOk] = useState(null);
  const abort = useRef(null);
  const bottom = useRef(null);
  const t = STRINGS[settings.uiLang] || STRINGS.en;
  const busy = messages.some((m) => m.status === "pending");

  useEffect(() => { setStored(messages.filter((m) => m.status !== "pending").slice(-40)); }, [messages, setStored]);
  useEffect(() => { bottom.current?.scrollIntoView?.({ behavior: "smooth" }); }, [messages.length]);
  useEffect(() => { document.documentElement.lang = settings.uiLang; }, [settings.uiLang]);
  useEffect(() => { health().then((h) => setOk(h.status === "ok")).catch(() => setOk(false)); }, []);
  const flash = useCallback((m) => { setToast(m); setTimeout(() => setToast(""), 2500); }, []);

  const patch = (id, p) => setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...p } : m)));

  const send = async (text) => {
    const q = text.trim();
    if (!q || busy) return;
    const id = uid();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setDraft("");
    setMessages((ms) => [...ms,
      { id: `${id}-u`, role: "user", text: q },
      { id, role: "assistant", status: "pending", question: q, mode: settings.mode, startedAt: Date.now() }]);
    link(q, ctrl.signal).then((l) => patch(id, { link: l })).catch(() => {}); // fast: shows the recognised scheme while the answer is generated
    try {
      const res = await ask({ question: q, mode: settings.mode, k: settings.k }, ctrl.signal);
      patch(id, { status: "done", res });
    } catch (e) {
      patch(id, { status: "error", error: friendlyError(e, t) });
    }
  };

  const clear = () => { setMessages([]); setShowSettings(false); };

  return (
    <div className={`app size-${settings.size}`}>
      <header>
        <div className="brand">
          <h1>KisanSaathi 🌱</h1>
          <p className="muted">{t.tagline}</p>
        </div>
        <div className="header-actions">
          <span className={`dot ${ok === null ? "" : ok ? "up" : "down"}`} title={ok === false ? t.statusDown : t.statusOk} aria-label={ok === false ? t.statusDown : t.statusOk} />
          <div className="seg" role="group" aria-label="language">
            <button className={settings.uiLang === "en" ? "on" : ""} onClick={() => setSettings((s) => ({ ...s, uiLang: "en" }))}>EN</button>
            <button className={settings.uiLang === "ta" ? "on" : ""} onClick={() => setSettings((s) => ({ ...s, uiLang: "ta" }))}>தமிழ்</button>
          </div>
          <button className="ghost" onClick={() => setShowSettings((v) => !v)} aria-label={t.settings}>⚙</button>
        </div>
      </header>

      {showSettings && <Settings settings={settings} setSettings={setSettings} t={t} onClear={clear} onClose={() => setShowSettings(false)} />}

      <main>
        {messages.length === 0 && (
          <div className="welcome">
            <p>{t.examples}:</p>
            <div className="examples">
              {[...EXAMPLES[settings.uiLang], ...EXAMPLES[settings.uiLang === "en" ? "ta" : "en"].slice(0, 1)].map((q) => (
                <button key={q} className="example" onClick={() => send(q)}>{q}</button>
              ))}
            </div>
            <p className="muted small">{t.verify}</p>
          </div>
        )}
        {messages.map((m) => {
          if (m.role === "user") return <div key={m.id} className="bubble user" lang={/[\u0b80-\u0bff]/.test(m.text) ? "ta" : "en"}>{m.text}</div>;
          if (m.status === "pending") return <Pending key={m.id} msg={m} t={t} onCancel={() => abort.current?.abort()} />;
          if (m.status === "error") return <div key={m.id} className="bubble assistant error" role="alert">{m.error}</div>;
          return <AssistantMessage key={m.id} msg={m} t={t} uiLang={settings.uiLang} debug={settings.debug} onToast={flash} />;
        })}
        <div ref={bottom} />
      </main>

      <footer>
        <Composer value={draft} setValue={setDraft} onSend={send} busy={busy} onStop={() => abort.current?.abort()} t={t}
          voiceLang={settings.uiLang} onToast={flash} />
        {messages.length > 0 && <p className="muted small center">{t.verify}</p>}
      </footer>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
