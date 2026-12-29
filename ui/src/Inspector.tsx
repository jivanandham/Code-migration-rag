import { useEffect, useState } from "react";
import { api } from "./api";
import { DOING, stages, STEP_NAMES } from "./steps";
import type { Detail, Run } from "./types";

export type Tab = "code" | "context" | "review" | "tests" | "steps";

interface Props {
  run: Run;
  id: string;
  past: boolean;
  tab: Tab;
  onTab: (tab: Tab) => void;
}

export function Inspector({ run, id, past, tab, onTab }: Props) {
  const [detail, setDetail] = useState<Detail>();
  const [error, setError] = useState("");
  const [answering, setAnswering] = useState(false);
  const unit = run.units.find((u) => u.id === id);
  const steps = run.steps.filter((s) => s.unit === id);
  const current = run.current?.unit === id ? run.current : null;
  const waiting = run.waiting === id;
  const active = ["preparing", "running", "stopping"].includes(run.status);

  useEffect(() => {
    let old = false;
    api.detail(id, past ? run.id : undefined)
      .then((d) => { if (!old) { setDetail(d); setError(""); } })
      .catch((e: Error) => { if (!old) setError(e.message); });
    return () => { old = true; };
  }, [id, past, run.id, steps.length, unit?.status, waiting]);

  if (!unit) return null;
  const answer = (approved: boolean) => {
    setAnswering(true);
    api.answer(id, approved).catch((e: Error) => setError(e.message)).finally(() => setAnswering(false));
  };
  const attempt = (current?.attempt ?? Math.max(0, ...steps.map((s) => s.attempt))) + 1;
  const reuse = steps.some((s) => s.step === "cache_hit");
  const tabs: [Tab, string][] = [
    ["code", "Code"], ["context", "Context"], ["review", "Review"], ["tests", "Tests"], ["steps", "Steps"],
  ];

  return (
    <article className="inspector">
      <h2>{unit.name === "__module__" ? "Top-level code" : unit.name}</h2>
      <p className="path">{unit.file}</p>
      <ol className="stages">
        {stages(steps, current, !active).map(({ step, state }) => (
          <li key={step} className={waiting && state === "running" ? "failed" : state} aria-current={state === "running" ? "step" : undefined}>
            {STEP_NAMES[step]}<span className="sr"> {state === "todo" ? "not yet" : state === "skipped" ? "not needed" : state}</span>
          </li>
        ))}
      </ol>
      <p className="doing" aria-live="polite">
        {current ? DOING[current.step] ?? "Working" : unit.status === "escalated" ? steps[steps.length - 1]?.summary
          : unit.status === "migrated" ? `Written to ${unit.files.join(", ")}` : unit.status === "pending" ? "Not started yet" : ""}
        {attempt > 1 && (current || unit.status === "migrated") && ` (attempt ${attempt})`}
        {reuse && unit.status === "migrated" && ". Reused an earlier translation"}
      </p>
      {waiting && (
        <div className="approval" role="alert">
          <h3>Write this change?</h3>
          <p>It passed review and tests, but it touches something sensitive:</p>
          <ul>{detail?.risks.map((r) => <li key={r}>{r}</li>)}</ul>
          <div className="actions">
            <button disabled={answering} onClick={() => answer(false)}>Reject</button>
            <button className="primary" disabled={answering || !detail} onClick={() => answer(true)}>Approve and write</button>
          </div>
        </div>
      )}
      {error && <p className="bad" role="alert">{error}</p>}
      <div className="tabs" role="tablist" aria-label="Details">
        {tabs.map(([key, name]) => (
          <button key={key} role="tab" id={`tab-${key}`} aria-selected={tab === key} aria-controls="panel" onClick={() => onTab(key)}>{name}</button>
        ))}
      </div>
      <div className="panel" id="panel" role="tabpanel" aria-labelledby={`tab-${tab}`} tabIndex={0}>
        {detail && <Panel tab={tab} detail={detail} written={unit.status === "migrated"} />}
      </div>
    </article>
  );
}

function Panel({ tab, detail, written }: { tab: Tab; detail: Detail; written: boolean }) {
  if (tab === "code") return <CodePanel detail={detail} written={written} />;
  if (tab === "context") {
    const { neighbors = [], mappings = [], tokens } = detail.context;
    if (tokens === undefined) return <p className="hint">The model has not been given any context yet.</p>;
    return (
      <>
        <h3>Related code from the graph</h3>
        {neighbors.length ? <ul>{neighbors.map((n) => <li key={n}>{n}</li>)}</ul> : <p className="hint">None. This code stands alone.</p>}
        <h3>Past translations used as examples</h3>
        {!mappings.length && <p className="hint">None yet. Every accepted unit adds one for later units.</p>}
        {mappings.map((m) => (
          <details key={m.id}>
            <summary>{m.source.trim().split("\n")[0]} <span className="hint">{Math.round(m.confidence * 100)}% reliable so far</span></summary>
            <Code text={m.source} /><Code text={m.target} />
          </details>
        ))}
        <p className="hint">{tokens.toLocaleString()} tokens of context</p>
      </>
    );
  }
  if (tab === "review") {
    if (!detail.review) return <p className="hint">Not reviewed yet.</p>;
    return (
      <>
        <h3>{detail.review.status === "approved" ? "Approved by the reviewer" : detail.review.status === "error" ? "The review did not work" : "Changes requested"}</h3>
        <p>{detail.review.summary}</p>
        <ul>{detail.review.issues.map((i, n) => <li key={n}><strong>{i.severity}</strong> {i.description}</li>)}</ul>
        {detail.rationale && <><h3>The translator's explanation</h3><p>{detail.rationale}</p></>}
      </>
    );
  }
  if (tab === "tests") {
    if (!detail.tests) return <p className="hint">Not tested yet.</p>;
    return (
      <>
        <h3>{detail.tests.passed ? "All checks passed" : "Checks failed"}</h3>
        {detail.tests.tests.map((t) => (
          <div key={t.name}>
            <p className={t.status === "pass" ? "ok" : "bad"}><strong>{t.name.replace("_", " ")}</strong> {t.status === "pass" ? "passed" : "failed"}</p>
            {t.message && <Code text={t.message} />}
          </div>
        ))}
        {detail.tests.stdout.trim() && <details><summary>Full output</summary><Code text={detail.tests.stdout} /></details>}
      </>
    );
  }
  return (
    <ul className="log">
      {detail.steps.map((s, i) => (
        <li key={i} className={s.ok ? "" : "bad"}>
          <strong>{STEP_NAMES[s.step] ?? s.step}</strong> <time>{new Date(s.at * 1000).toLocaleTimeString()}</time>
          <p>{s.summary}</p>
          {s.model && s.model !== "cache" && <p className="hint">{s.model}, {(s.tokens_in + s.tokens_out).toLocaleString()} tokens, ${s.cost.toFixed(4)}</p>}
        </li>
      ))}
    </ul>
  );
}

function CodePanel({ detail, written }: { detail: Detail; written: boolean }) {
  const [diff, setDiff] = useState(false);
  const canDiff = detail.changes.some((c) => c.diff.length);
  return (
    <div className="compare">
      <section><h3>Existing code</h3><Code text={detail.source} numbered /></section>
      <section>
        <h3>
          New code
          {canDiff && <button className="link" onClick={() => setDiff(!diff)}>{diff ? "Show whole file" : "Show only changes"}</button>}
        </h3>
        {!detail.changes.length && <p className="hint">Nothing written yet.</p>}
        {detail.changes.map((c) => (
          <div key={c.path}>
            <p className="path">{c.path}{c.change === "delete" ? " (deletes this file)" : ""}{!written && " (not written to your folder)"}</p>
            {diff && c.diff.length ? <DiffLines lines={c.diff} /> : c.change !== "delete" && <Code text={c.content} numbered />}
          </div>
        ))}
      </section>
    </div>
  );
}

function DiffLines({ lines }: { lines: string[] }) {
  const kind = (l: string) => (l.startsWith("+") ? "added" : l.startsWith("-") ? "removed" : l.startsWith("@@") ? "place" : "");
  return <pre>{lines.map((l, i) => <span key={i} className={kind(l)}>{l || " "}{"\n"}</span>)}</pre>;
}

function Code({ text, numbered }: { text: string; numbered?: boolean }) {
  const lines = text.replace(/\n$/, "").split("\n");
  return <pre className={numbered ? "numbered" : ""}>{lines.map((l, i) => <span key={i}>{l}{"\n"}</span>)}</pre>;
}
