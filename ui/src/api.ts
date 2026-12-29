import type { Check, Detail, Form, GraphDb, Options, PastRun, Run } from "./types";

async function call<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, body === undefined ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The migration server is not answering. Is `mig ui` still running?");
  }
  if (response.ok) return response.json() as Promise<T>;
  const text = await response.text();
  let message = text || `The server answered with an error (${response.status})`;
  try {
    message = (JSON.parse(text) as { error?: string }).error ?? message;
  } catch {
    // Plain text is already readable
  }
  throw new Error(message);
}

const q = encodeURIComponent;

export const api = {
  options: () => call<Options>("/api/options"),
  folders: (path: string) => call<{ path: string; parent: string; folders: string[] }>(`/api/folders?path=${q(path)}`),
  check: (form: Form) => call<Check[]>("/api/check", form),
  graphDb: () => call<GraphDb>("/api/graph-db"),
  startGraphDb: () => call<GraphDb>("/api/graph-db/start", {}),
  start: (form: Form) => call<Run>("/api/run", form),
  run: () => call<Run | null>("/api/run"),
  stop: () => call("/api/run/stop", {}),
  answer: (unit: string, approved: boolean) => call("/api/run/answer", { unit, approved }),
  history: () => call<PastRun[]>("/api/history"),
  pastRun: (id: string) => call<Run>(`/api/history/${q(id)}`),
  detail: (unit: string, pastRun?: string) =>
    call<Detail>(pastRun ? `/api/history/${q(pastRun)}/unit?id=${q(unit)}` : `/api/run/unit?id=${q(unit)}`),
};
