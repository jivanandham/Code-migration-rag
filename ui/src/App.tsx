import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { applyEvent, follow } from "./events";
import { RunView } from "./RunView";
import { Setup } from "./Setup";
import type { Options, Run } from "./types";

const ACTIVE = ["preparing", "running", "stopping"];

export function App() {
  const [options, setOptions] = useState<Options>();
  const [live, setLive] = useState<Run | null>(null);
  const [past, setPast] = useState<Run | null>(null);
  const [page, setPage] = useState<"setup" | "live" | "past">("setup");
  const [connected, setConnected] = useState(true);
  const [error, setError] = useState("");

  const watch = useCallback((run: Run) => {
    setLive(run);
    setPage("live");
  }, []);

  useEffect(() => {
    Promise.all([api.options(), api.run()]).then(([o, run]) => {
      setOptions(o);
      if (run) watch(run);
    }).catch((e: Error) => setError(e.message));
  }, [watch]);

  // One connection per run: `started` changes only when another run begins
  const active = live !== null && ACTIVE.includes(live.status);
  useEffect(() => {
    if (!active) return;
    let close = () => {};
    let gone = false;
    // Start from a fresh picture, so nothing between the two calls is missed
    api.run().then((run) => {
      if (gone || !run) return;
      setLive(run);
      close = follow(run.last_event, (events) => setLive((r) => (r ? events.reduce(applyEvent, r) : r)), setConnected);
    }).catch(() => setConnected(false));
    return () => {
      gone = true;
      // Let the last events arrive before the connection closes itself
      window.setTimeout(close, 1500);
    };
  }, [active]);

  const openPast = (id: string) => {
    api.pastRun(id).then((run) => {
      setPast(run);
      setPage("past");
    }).catch((e: Error) => setError(e.message));
  };

  if (error && !options) return <main className="setup"><h1>Cannot open the UI</h1><p className="bad">{error}</p></main>;
  if (!options) return <p className="loading">Loading</p>;

  const run = page === "live" ? live : page === "past" ? past : null;
  if (run) {
    return (
      <RunView
        key={page + run.id}
        run={run}
        languages={options.languages}
        past={page === "past"}
        connected={page === "past" || connected || !active}
        onLeave={() => setPage("setup")}
      />
    );
  }
  return (
    <Setup
      options={options}
      live={live}
      error={error}
      onStarted={watch}
      onOpenLive={() => setPage("live")}
      onOpenPast={openPast}
    />
  );
}
