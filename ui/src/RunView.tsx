import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { GraphView } from "./GraphView";
import { Inspector, type Tab } from "./Inspector";
import { STEP_NAMES } from "./steps";
import type { Language, Run } from "./types";

interface Props {
  run: Run;
  languages: Language[];
  past: boolean;
  connected: boolean;
  onLeave: () => void;
}

function useClock(on: boolean) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    if (!on) return;
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, [on]);
  return now;
}

export function duration(seconds: number) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const rest = `${String(Math.floor(s / 60) % 60).padStart(h ? 2 : 1, "0")}:${String(s % 60).padStart(2, "0")}`;
  return h ? `${h}:${rest}` : rest;
}

export function RunView({ run, languages, past, connected, onLeave }: Props) {
  const [picked, setPicked] = useState("");
  const [error, setError] = useState("");
  const [tab, setTab] = useState<Tab>("code");
  const active = ["preparing", "running", "stopping"].includes(run.status);
  const now = useClock(active);
  const title = (name: string) => languages.find((l) => l.name === name)?.title ?? name;
  const migrated = run.units.filter((u) => u.status === "migrated").length;
  const needsYou = run.units.filter((u) => u.status === "escalated").length + (run.waiting ? 1 : 0);
  // Without a choice, the page follows the migration
  const last = run.steps[run.steps.length - 1]?.unit ?? "";
  const followed = run.waiting || run.current?.unit || (active ? last : "");
  const shown = picked || followed;
  const pick = useCallback((id: string) => setPicked((p) => (p === id ? "" : id)), []);

  const state = {
    preparing: "Getting ready", running: run.waiting ? "Waiting for you" : "Running", stopping: "Stopping after this step",
    finished: needsYou ? "Finished, some code needs you" : "Finished", stopped: "Stopped", failed: "Could not continue",
  }[run.status];

  return (
    <div className="run">
      <header>
        <button className="link" onClick={onLeave}>{active ? "New migration" : "Back"}</button>
        <div className="run-title">
          <h1>{title(run.lang)} to {title(run.target_lang)}</h1>
          <p className="path" title={`${run.source} to ${run.target}`}>{run.target}</p>
        </div>
        <dl className="figures">
          <div className={run.waiting || run.status === "failed" ? "alert" : ""}><dt>Status</dt><dd aria-live="polite">{state}</dd></div>
          <div><dt>Migrated</dt><dd>{migrated} of {run.units.length}</dd></div>
          <div className={needsYou ? "alert" : ""}><dt>Needs you</dt><dd>{needsYou}</dd></div>
          <div><dt>Time</dt><dd>{run.started_at ? duration((run.ended_at ?? now) - run.started_at) : "0:00"}</dd></div>
          <div><dt>Model cost</dt><dd>${run.cost.toFixed(3)}</dd></div>
        </dl>
        {active && !past && (
          <button className="stop" disabled={run.status === "stopping"} onClick={() => api.stop().catch((e: Error) => setError(e.message))}>
            Stop
          </button>
        )}
      </header>
      {!connected && <p className="banner" role="alert">Lost the connection to the migration. Trying again. Check that `mig ui` is still running.</p>}
      {(run.error || error) && <p className="banner" role="alert">{run.error || error}</p>}
      {run.units.length === 0 ? (
        <section className="preparing">
          <h2>{active ? "Getting ready" : "Nothing was migrated"}</h2>
          <ol>{run.messages.map((m, i) => <li key={i}>{m}</li>)}</ol>
        </section>
      ) : (
        <div className="work">
          <section className="graph" aria-label="Code units and what they need">
            <GraphView run={run} focus={shown} selected={picked} onSelect={pick} active={active} />
            <GraphStatus run={run} past={past} />
          </section>
          <aside>
            {picked && active && <button className="link follow" onClick={() => setPicked("")}>Follow the migration</button>}
            {shown ? <Inspector key={shown} run={run} id={shown} past={past} tab={tab} onTab={setTab} /> : <Overview run={run} onPick={setPicked} />}
          </aside>
        </div>
      )}
    </div>
  );
}

function GraphStatus({ run, past }: { run: Run; past: boolean }) {
  if (past || !run.graph.backend) return null;
  const c = run.graph.counts;
  const count = (n = 0, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
  const parts = [
    count(c.units, "unit", "units"), count(c.dependencies, "dependency", "dependencies"),
    count(c.files, "new file", "new files"), count(c.mappings, "learned translation", "learned translations"),
  ].join(", ");
  return (
    <p className="graph-status">
      {run.graph.backend === "neo4j"
        ? <><strong>In Neo4j:</strong> {parts}. <a href="http://localhost:7474" target="_blank" rel="noreferrer">Open Neo4j</a></>
        : <><strong>In memory:</strong> {parts}</>}
      {run.graph.error && <span className="bad"> {run.graph.error}</span>}
    </p>
  );
}

function Overview({ run, onPick }: { run: Run; onPick: (id: string) => void }) {
  const needs = run.units.filter((u) => u.status === "escalated");
  const open = run.units.filter((u) => u.status !== "migrated" && u.status !== "escalated").length;
  const reason = (id: string) => [...run.steps].reverse().find((s) => s.unit === id)?.summary ?? "";
  return (
    <div className="overview">
      <h2>{needs.length ? "Code that needs you" : open ? "Not finished" : "Everything is migrated"}</h2>
      {open > 0 && <p>{open} of {run.units.length} units were not migrated. The code already written stays in place.</p>}
      <ul>
        {needs.map((u) => (
          <li key={u.id}>
            <button className="link" onClick={() => onPick(u.id)}>{u.name}</button>
            <p>{reason(u.id)}</p>
          </li>
        ))}
      </ul>
      <p className="hint">Select a card to see its code, review and tests.</p>
      <h2>Latest steps</h2>
      <ul className="log">
        {run.steps.slice(-12).reverse().map((s, i) => (
          <li key={i} className={s.ok ? "" : "bad"}><strong>{STEP_NAMES[s.step] ?? s.step}</strong> {s.unit}</li>
        ))}
      </ul>
    </div>
  );
}
