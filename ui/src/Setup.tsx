import { useEffect, useId, useRef, useState } from "react";
import { api } from "./api";
import type { Check, Form, GraphDb, Options, PastRun, Run } from "./types";

const SAVED = "last-migration";

function lastForm(folder: string): Form {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED) ?? "") as Form;
    if (saved.source !== undefined) return saved;
  } catch {
    // Nothing saved yet
  }
  return { source: folder, target: "", lang: "", target_lang: "" };
}

interface Props {
  options: Options;
  live: Run | null;
  error: string;
  onStarted: (run: Run) => void;
  onOpenLive: () => void;
  onOpenPast: (id: string) => void;
}

export function Setup({ options, live, error, onStarted, onOpenLive, onOpenPast }: Props) {
  const [form, setForm] = useState(() => lastForm(options.folder));
  const [checks, setChecks] = useState<Check[] | null>(null);
  const [checking, setChecking] = useState(false);
  const [problem, setProblem] = useState("");
  const [starting, setStarting] = useState(false);
  const busy = live !== null && ["preparing", "running", "stopping"].includes(live.status);
  const complete = Object.values(form).every((v) => v.trim());
  const set = (change: Partial<Form>) => setForm((f) => ({ ...f, ...change }));

  useEffect(() => {
    setChecks(null);
    if (!complete) return;
    let old = false;
    setChecking(true);
    const timer = window.setTimeout(() => {
      api.check(form)
        .then((c) => { if (!old) { setChecks(c); setProblem(""); } })
        .catch((e: Error) => { if (!old) setProblem(e.message); })
        .finally(() => { if (!old) setChecking(false); });
    }, 400);
    return () => { old = true; window.clearTimeout(timer); };
  }, [form, complete]);

  const start = () => {
    setStarting(true);
    localStorage.setItem(SAVED, JSON.stringify(form));
    api.start(form).then(onStarted).catch((e: Error) => { setProblem(e.message); setStarting(false); });
  };

  const ready = checks !== null && checks.every((c) => c.ok);
  const target = options.languages.find((l) => l.name === form.target_lang);

  return (
    <main className="setup">
      <h1>Move a codebase to another language</h1>
      {busy && (
        <p className="notice">
          A migration is running. <button className="link" onClick={onOpenLive}>Watch it</button>
        </p>
      )}
      <form onSubmit={(e) => { e.preventDefault(); if (ready && !busy) start(); }}>
        <fieldset>
          <legend>From</legend>
          <Languages label="Language" value={form.lang} options={options.languages} onChange={(lang) => set({ lang })} />
          <Folder label="Folder with the existing code" value={form.source} onChange={(source) => set({ source })} />
        </fieldset>
        <fieldset>
          <legend>To</legend>
          <Languages
            label="Language" value={form.target_lang} options={options.languages.filter((l) => l.target)}
            onChange={(target_lang) => set({ target_lang })}
          />
          <Folder label="Folder for the new code" value={form.target} onChange={(t) => set({ target: t })} />
          {target && <p className="hint">Put your tests here first: {target.tests.slice(0, 2).join(" or ")}, or run_tests.sh. New code is only accepted when they pass.</p>}
        </fieldset>
        <section className="checks" aria-live="polite">
          <h2>Before you start</h2>
          {!complete && <p className="hint">Choose both folders and languages to check the setup.</p>}
          {complete && checking && !checks && <p className="hint">Checking</p>}
          <ul>
            {checks?.map((c) => (
              <li key={c.name} className={c.ok ? "ok" : "bad"}>
                <Mark ok={c.ok} />
                <div><strong>{c.name}</strong><p>{c.detail}</p></div>
              </li>
            ))}
          </ul>
          <GraphDatabase />
          {(problem || error) && <p className="bad" role="alert">{problem || error}</p>}
          <button className="primary" disabled={!ready || busy || starting}>{starting ? "Starting" : "Start migration"}</button>
        </section>
      </form>
      <PastRuns options={options} onOpen={onOpenPast} />
    </main>
  );
}

export function Mark({ ok }: { ok: boolean }) {
  return (
    <svg className="mark" viewBox="0 0 16 16" role="img" aria-label={ok ? "Ready" : "Needs attention"}>
      <path d={ok ? "M3 8.5l3.5 3.5L13 4.5" : "M8 3v6.5M8 12.2v.6"} />
    </svg>
  );
}

function Languages({ label, value, options, onChange }: {
  label: string; value: string; options: Options["languages"]; onChange: (v: string) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="" disabled>Choose a language</option>
        {[...options].sort((a, b) => a.title.localeCompare(b.title)).map((l) => <option key={l.name} value={l.name}>{l.title}</option>)}
      </select>
    </div>
  );
}

function Folder({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  const id = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const [here, setHere] = useState<{ path: string; parent: string; folders: string[] }>();
  const [error, setError] = useState("");
  const go = (path: string) => api.folders(path).then((f) => { setHere(f); setError(""); }).catch((e: Error) => {
    setError(e.message);
    if (path) void api.folders("").then(setHere);
  });
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="with-button">
        <input id={id} value={value} spellCheck={false} autoComplete="off" onChange={(e) => onChange(e.target.value)} />
        <button type="button" onClick={() => { void go(value); dialog.current?.showModal(); }}>Browse</button>
      </div>
      <dialog ref={dialog} aria-label={label}>
        <h2>{label}</h2>
        <p className="path">{here?.path}</p>
        {error && <p className="bad">{error}</p>}
        <ul className="folders">
          {here?.parent && <li><button type="button" onClick={() => void go(here.parent)}>Up one folder</button></li>}
          {here?.folders.map((f) => (
            <li key={f}><button type="button" onClick={() => void go(`${here.path}/${f}`)}>{f}</button></li>
          ))}
          {here && !here.folders.length && <li className="hint">No folders inside</li>}
        </ul>
        <div className="actions">
          <button type="button" onClick={() => dialog.current?.close()}>Cancel</button>
          <button type="button" className="primary" onClick={() => { if (here) onChange(here.path); dialog.current?.close(); }}>
            Use this folder
          </button>
        </div>
      </dialog>
    </div>
  );
}

function GraphDatabase() {
  const [db, setDb] = useState<GraphDb>();
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { api.graphDb().then(setDb).catch((e: Error) => setError(e.message)); }, []);
  const start = () => {
    setStarting(true);
    setError("");
    api.startGraphDb().then(setDb).catch((e: Error) => setError(e.message)).finally(() => setStarting(false));
  };
  return (
    <div className="graph-db">
      <strong>Graph database</strong>
      {!db && !error && <p>Checking</p>}
      {db?.running && (
        <p>
          Neo4j is running and will store the code graph. <a href={db.url} target="_blank" rel="noreferrer">Open Neo4j</a>
          {db.password_file && <span className="hint"> User {db.user}, password in {db.password_file}</span>}
        </p>
      )}
      {db && !db.running && (
        <p>
          Optional. Without Neo4j, the graph exists only during the run.{" "}
          <button type="button" onClick={start} disabled={starting}>{starting ? "Starting Neo4j, up to a few minutes" : "Start Neo4j"}</button>
        </p>
      )}
      {error && <p className="bad">{error}</p>}
    </div>
  );
}

function PastRuns({ options, onOpen }: { options: Options; onOpen: (id: string) => void }) {
  const [runs, setRuns] = useState<PastRun[]>([]);
  useEffect(() => { api.history().then(setRuns).catch(() => setRuns([])); }, []);
  if (!runs.length) return null;
  const title = (name: string) => options.languages.find((l) => l.name === name)?.title ?? name;
  return (
    <section className="past">
      <h2>Past migrations</h2>
      <table>
        <thead><tr><th>Migration</th><th>Started</th><th>Result</th><th>Cost</th></tr></thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id}>
              <td>
                <button className="link" onClick={() => onOpen(r.id)}>{title(r.lang)} to {title(r.target_lang)}</button>
                {r.source && <div className="path">{r.source}</div>}
              </td>
              <td>{new Date(r.started_at * 1000).toLocaleString()}</td>
              <td>{r.migrated} of {r.units} migrated{r.needs_you > 0 && `, ${r.needs_you} ${r.needs_you === 1 ? "needs" : "need"} you`}</td>
              <td>${r.cost.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
