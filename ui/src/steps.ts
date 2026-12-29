import type { Current, Step } from "./types";

export const STEP_NAMES: Record<string, string> = {
  retrieve: "Find context",
  cache_hit: "Reuse",
  translate: "Translate",
  code_review: "Review",
  verify: "Test",
  review: "Your approval",
  promote: "Write",
  record: "Learn",
  escalate: "Hand to you",
};

export const DOING: Record<string, string> = {
  retrieve: "Finding related code and past translations",
  translate: "Writing the new code",
  code_review: "A second model is reviewing the new code",
  verify: "Compiling and testing in the sandbox",
  review: "Waiting for your approval",
};

const PIPELINE = ["retrieve", "translate", "code_review", "verify", "review", "promote", "record"];

export type StageState = "done" | "failed" | "running" | "skipped" | "todo";

/** How far a unit is, looking only at its latest attempt. */
export function stages(steps: Step[], current: Current | null, over: boolean): { step: string; state: StageState }[] {
  const lastTry = Math.max(
    steps.map((s) => s.step).lastIndexOf("translate"),
    steps.map((s) => s.step).lastIndexOf("cache_hit"),
  );
  // While a new attempt is being written, the results of the previous one are old
  const latest = current?.step === "translate" ? [] : steps.slice(Math.max(lastTry, 0));
  const state = new Map<string, StageState>();
  if (steps.some((s) => s.step === "retrieve")) state.set("retrieve", "done");
  for (const s of latest) state.set(s.step === "cache_hit" ? "translate" : s.step, s.ok ? "done" : "failed");
  if (current) state.set(current.step, "running");
  const written = state.has("promote") || state.has("record");
  return PIPELINE.map((step) => {
    const known = state.get(step);
    if (known) return { step, state: known };
    return { step, state: written || (over && step === "review") ? "skipped" : "todo" };
  });
}
