export type UnitStatus = "pending" | "in_progress" | "migrated" | "escalated" | string;

export interface Unit {
  id: string;
  name: string;
  kind: string;
  file: string;
  status: UnitStatus;
  retries: number;
  cost: number;
  decision: string;
  files: string[];
}

export interface Step {
  unit: string;
  step: string;
  at: number;
  ok: boolean;
  summary: string;
  model: string;
  attempt: number;
  tokens_in: number;
  tokens_out: number;
  cost: number;
}

export interface Current {
  unit: string;
  step: string;
  attempt: number;
}

export type RunStatus = "preparing" | "running" | "stopping" | "finished" | "stopped" | "failed";

export interface Graph {
  backend: string;
  counts: { units?: number; dependencies?: number; files?: number; mappings?: number };
  error?: string;
}

export interface Run {
  id: string;
  source: string;
  target: string;
  lang: string;
  target_lang: string;
  cost: number;
  started_at: number | null;
  ended_at: number | null;
  units: Unit[];
  dependencies: [string, string][];
  steps: Step[];
  status: RunStatus;
  error: string;
  messages: string[];
  current: Current | null;
  waiting: string;
  graph: Graph;
  last_event: number;
}

export type RunEvent =
  | { type: "status"; status: RunStatus; error: string }
  | { type: "message"; text: string }
  | { type: "run"; run: Partial<Run> }
  | { type: "unit"; unit: Unit; cost: number }
  | { type: "step_started"; current: Current }
  | { type: "step_done"; step: Step }
  | { type: "waiting"; unit: string }
  | { type: "graph"; graph: Graph };

export interface Detail extends Unit {
  source: string;
  changes: { path: string; change: string; content: string; diff: string[] }[];
  rationale: string;
  risks: string[];
  review: { status: string; summary: string; issues: { severity: string; description: string; file_path: string }[] } | null;
  tests: { passed: boolean; stdout: string; stderr: string; tests: { name: string; status: string; message: string }[] } | null;
  context: {
    neighbors?: string[];
    tokens?: number;
    mappings?: { id: string; kind: string; confidence: number; source: string; target: string }[];
  };
  steps: Step[];
}

export interface Language {
  name: string;
  title: string;
  target: boolean;
  tests: string[];
}

export interface Model {
  model: string;
  sent_to: string;
  problem: string;
}

export interface Options {
  folder: string;
  languages: Language[];
  models: Record<"cheap" | "strong" | "embedding", Model>;
}

export interface Check {
  name: string;
  ok: boolean;
  detail: string;
}

export interface PastRun {
  id: string;
  source: string;
  target: string;
  lang: string;
  target_lang: string;
  started_at: number;
  cost: number;
  units: number;
  migrated: number;
  needs_you: number;
}

export interface GraphDb {
  running: boolean;
  url: string;
  user: string;
  password_file: string;
}

export interface Form {
  source: string;
  target: string;
  lang: string;
  target_lang: string;
}
