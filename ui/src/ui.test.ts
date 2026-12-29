import { describe, expect, it } from "vitest";
import { applyEvent } from "./events";
import { arrange, CARD, layers } from "./layout";
import { stages } from "./steps";
import type { Run, Step, Unit } from "./types";

const unit = (id: string, status = "pending"): Unit => ({
  id, name: id, kind: "function", file: "a.py", status, retries: 0, cost: 0, decision: "", files: [],
});
const step = (name: string, ok = true): Step => ({
  unit: "a", step: name, at: 0, ok, summary: "", model: "", attempt: 0, tokens_in: 0, tokens_out: 0, cost: 0,
});
const run: Run = {
  id: "r", source: "", target: "", lang: "", target_lang: "", cost: 0, started_at: 1, ended_at: null,
  units: [unit("a"), unit("b")], dependencies: [], steps: [], status: "running", error: "", messages: [],
  current: null, waiting: "", graph: { backend: "", counts: {} }, last_event: 0,
};

describe("layers", () => {
  it("puts every unit above what it needs", () => {
    const l = layers(["app", "tax", "rate", "log"], [["app", "tax"], ["tax", "rate"], ["app", "log"]]);
    expect(Object.fromEntries(l)).toEqual({ rate: 0, log: 0, tax: 1, app: 2 });
  });
  it("copes with circles, self references and unknown units", () => {
    const l = layers(["a", "b", "c"], [["a", "b"], ["b", "a"], ["c", "c"], ["c", "a"], ["a", "gone"]]);
    expect([...l.keys()].sort()).toEqual(["a", "b", "c"]);
    expect(l.get("c")!).toBeGreaterThan(l.get("a")!);
  });
  it("copes with very long chains", () => {
    const ids = Array.from({ length: 20000 }, (_, i) => `u${i}`);
    const l = layers(ids, ids.slice(1).map((id, i) => [ids[i]!, id]));
    expect(l.get("u0")).toBe(19999);
  });
});

describe("arrange", () => {
  it("keeps cards apart and inside their own band", () => {
    const units = Array.from({ length: 60 }, (_, i) => unit(`u${i}`));
    const { cards, bands, width } = arrange(units, units.slice(40).map((u, i) => [u.id, `u${i}`]));
    expect(cards).toHaveLength(60);
    for (const [i, a] of cards.entries()) {
      expect(a.x + CARD.width).toBeLessThanOrEqual(width);
      expect(bands.some((b) => a.y >= b.y && a.y + CARD.height <= b.y + b.height)).toBe(true);
      for (const b of cards.slice(i + 1)) {
        expect(Math.abs(a.x - b.x) >= CARD.width || Math.abs(a.y - b.y) >= CARD.height).toBe(true);
      }
    }
  });
});

describe("events", () => {
  it("updates one unit and clears what was going on when the run ends", () => {
    let r = applyEvent(run, { type: "step_started", current: { unit: "a", step: "translate", attempt: 0 } });
    r = applyEvent(r, { type: "unit", unit: unit("a", "migrated"), cost: 0.5 });
    expect(r.units.map((u) => u.status)).toEqual(["migrated", "pending"]);
    expect(r.cost).toBe(0.5);
    r = applyEvent(r, { type: "status", status: "stopped", error: "" });
    expect(r.current).toBeNull();
    expect(r.ended_at).not.toBeNull();
  });
});

describe("stages", () => {
  const show = (...args: Parameters<typeof stages>) => stages(...args).map((s) => s.state);
  it("shows the latest attempt, not old failures", () => {
    const failed = [step("retrieve"), step("translate"), step("code_review"), step("verify", false)];
    expect(show(failed, null, false)).toEqual(["done", "done", "done", "failed", "todo", "todo", "todo"]);
    expect(show(failed, { unit: "a", step: "translate", attempt: 1 }, false))
      .toEqual(["done", "running", "todo", "todo", "todo", "todo", "todo"]);
  });
  it("marks approval as not needed once the code is written", () => {
    const all = ["retrieve", "translate", "code_review", "verify", "promote", "record"].map((s) => step(s));
    expect(show(all, null, true)).toEqual(["done", "done", "done", "done", "skipped", "done", "done"]);
  });
});
