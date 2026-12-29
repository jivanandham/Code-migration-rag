import type { Run, RunEvent } from "./types";

/** The run after one event from the server. */
export function applyEvent(run: Run, event: RunEvent): Run {
  switch (event.type) {
    case "status": {
      const over = !["preparing", "running", "stopping"].includes(event.status);
      return {
        ...run, status: event.status, error: event.error,
        ...(over ? { current: null, waiting: "", ended_at: run.ended_at ?? Date.now() / 1000 } : {}),
      };
    }
    case "message":
      return { ...run, messages: [...run.messages, event.text] };
    case "run":
      return { ...run, ...event.run };
    case "unit":
      return { ...run, cost: event.cost, units: run.units.map((u) => (u.id === event.unit.id ? event.unit : u)) };
    case "step_started":
      return { ...run, current: event.current };
    case "step_done":
      return { ...run, current: null, steps: [...run.steps, event.step] };
    case "waiting":
      return { ...run, waiting: event.unit };
    case "graph":
      return { ...run, graph: event.graph };
  }
}

/** Follow a run. The browser reconnects by itself and resumes where it was. */
export function follow(after: number, onEvents: (events: RunEvent[]) => void, onConnection: (ok: boolean) => void) {
  const source = new EventSource(`/api/events?after=${after}`);
  let queue: RunEvent[] = [];
  const flush = () => {
    if (queue.length) onEvents(queue);
    queue = [];
  };
  // Many events can arrive at once; one update per batch keeps the page smooth
  const timer = window.setInterval(flush, 80);
  source.onopen = () => onConnection(true);
  source.onerror = () => onConnection(false);
  source.onmessage = (m) => queue.push(JSON.parse(m.data as string) as RunEvent);
  const close = () => {
    window.clearInterval(timer);
    source.close();
  };
  source.addEventListener("end", () => {
    flush();
    close();
  });
  return close;
}
