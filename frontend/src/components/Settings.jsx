import { MODES } from "../i18n.js";

export function Settings({ settings, setSettings, t, onClear, onClose }) {
  const set = (k, v) => setSettings((s) => ({ ...s, [k]: v }));
  return (
    <aside className="settings" role="dialog" aria-label={t.settings}>
      <div className="settings-head"><h3>{t.settings}</h3><button className="ghost" onClick={onClose} aria-label="close">✕</button></div>
      <label>{t.mode}
        <select value={settings.mode} onChange={(e) => set("mode", e.target.value)}>
          {MODES.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
        </select>
      </label>
      <label>{t.results}: {settings.k}
        <input type="range" min="3" max="8" value={settings.k} onChange={(e) => set("k", Number(e.target.value))} />
      </label>
      <label>{t.textSize}
        <select value={settings.size} onChange={(e) => set("size", e.target.value)}>
          <option value="s">A</option><option value="m">A+</option><option value="l">A++</option>
        </select>
      </label>
      <label className="check"><input type="checkbox" checked={settings.debug} onChange={(e) => set("debug", e.target.checked)} /> {t.debug}</label>
      <button className="ghost danger" onClick={onClear}>{t.clear}</button>
    </aside>
  );
}
