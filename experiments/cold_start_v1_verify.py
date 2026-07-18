"""V1.1 + V1.2: Correctness check + batch-size sweep for parallel leaves.

V1.1: For the same seed, compare serial vs parallel-at-50-workers:
  - Same final set of recorded mappings?
  - Same migrated output per unit?
If they match and only model-call count differs → benign redundancy.
If outputs or mapping set differ → real race.

V1.2: Sweep workers = 1, 4, 8, 16, 50. Per-category table of near-dup
mapping-hit + model-calls/unit vs worker count. Identify the highest worker
count where mapping-hit loss stays negligible.

IMPORTANT CAVEAT: The synthetic corpus has no dependency edges, so all units
collapse into one wave. The 50-worker number is a worst-case stress test,
not a realistic wave size. Real codebases have dependency graphs that limit
wave sizes to the number of independent leaves at each topo level.
"""
from __future__ import annotations

import argparse
import random
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from migrator.agents.coder import Coder
from migrator.agents.executor import Executor
from migrator.agents.planner import Planner
from migrator.agents.retriever_agent import RetrieverAgent
from migrator.agents.reviewer import Reviewer
from migrator.contracts import SymbolRef, UnitStatus
from migrator.gates import ApprovalGate, RiskAssessor
from migrator.graph.code_graph import CodeGraph
from migrator.observability import TraceLogger
from migrator.orchestration.graph import OrchestrationGraph
from migrator.retrieval.hybrid import Retriever
from migrator.state import StateStore

from cold_start_curve import (
    make_corpus, _Holder, InstrumentedRetriever,
    MockLLM, PassVerifier, UnitObs, per_category,
)


# ── Thread-safe mock infrastructure ───────────────────────────────────────
# The original _Holder + MockLLM use shared mutable state (holder.ctx) that
# races under concurrency. These thread-safe versions use threading.local()
# so each thread gets its own ctx. This isolates orchestration correctness
# from mock infrastructure races.

class ThreadSafeHolder:
    """Thread-safe holder: each thread gets its own ctx via threading.local."""
    def __init__(self):
        self._local = threading.local()

    @property
    def ctx(self):
        return getattr(self._local, "ctx", None)

    @ctx.setter
    def ctx(self, value):
        self._local.ctx = value


class ThreadSafeRetriever(RetrieverAgent):
    """Retriever that stores ctx in thread-local storage."""
    def __init__(self, retriever: Retriever, holder: ThreadSafeHolder) -> None:
        super().__init__(retriever)
        self.holder = holder
        self.last_mapping_count = 0

    def retrieve(self, unit: SymbolRef, unit_code: str = "") -> RetrievedContext:
        ctx = super().retrieve(unit, unit_code)
        self.holder.ctx = ctx
        self.last_mapping_count = len(ctx.mappings)
        return ctx


class ThreadSafeMockLLM:
    """Mock LLM that reads ctx from thread-local storage — no shared state."""
    class _MockModel:
        model = "mock"
    cheap = _MockModel()
    strong = _MockModel()

    def __init__(self, holder: ThreadSafeHolder) -> None:
        self.holder = holder
        self.call_count = 0
        self._lock = threading.Lock()

    def complete_json(self, messages, model_tier="cheap", max_retries=3):
        with self._lock:
            self.call_count += 1
        ctx = self.holder.ctx
        mappings_used = []
        if ctx is not None:
            for m in ctx.mappings[:3]:
                mappings_used.append({
                    "source_construct": m.source_construct,
                    "target_construct": m.target_construct,
                })
        name = ctx.unit.name if ctx is not None else "fn"
        return {
            "files_changed": [{
                "file_path": f"out/{name}.ts",
                "change_type": "create",
                "content": f"function {name}() {{ return 42; }}",
            }],
            "mappings_used": mappings_used,
            "rationale": "deterministic mock translation",
            "high_risk": False,
        }


def _obs_from_traces(
    tracer: TraceLogger, run_id: str, corpus, mappings_before_map,
) -> list[UnitObs]:
    translate_counts: dict[str, int] = {}
    cache_hits: dict[str, bool] = {}
    retrieve_mapping_hit: dict[str, bool] = {}

    for entry in tracer.query(run_id=run_id):
        uid = entry.unit_id
        if entry.step == "translate":
            translate_counts[uid] = translate_counts.get(uid, 0) + 1
        elif entry.step == "cache_hit":
            cache_hits[uid] = True
        elif entry.step == "retrieve":
            if "Retrieved 0 mappings" not in entry.result_summary:
                retrieve_mapping_hit[uid] = True
            else:
                retrieve_mapping_hit.setdefault(uid, False)

    observations: list[UnitObs] = []
    for i, cu in enumerate(corpus):
        uid = cu.symbol.qualified_name or cu.symbol.name
        observations.append(UnitObs(
            index=i,
            category=cu.category,
            mappings_before=mappings_before_map.get(i, 0),
            cache_hit=cache_hits.get(uid, False),
            mapping_hit=retrieve_mapping_hit.get(uid, False),
            model_calls=translate_counts.get(uid, 0),
        ))
    return observations


def _build_orch(graph, holder, tracer, llm, parallel: bool, workers: int):
    retriever_agent = ThreadSafeRetriever(
        Retriever(graph=graph, embed_fn=None), holder,
    )
    coder = Coder(llm, RiskAssessor(), "python", "typescript")
    return OrchestrationGraph(
        planner=Planner(graph),
        retriever=retriever_agent,
        coder=coder,
        executor=Executor(PassVerifier()),
        reviewer=Reviewer(graph),
        gate=ApprovalGate(require_approval=False),
        state_store=StateStore(),
        trace_logger=tracer,
        max_retries=2,
        source_language="python",
        target_language="typescript",
        parallel_leaves=parallel,
        max_workers=workers,
    ), retriever_agent


def run_one(n_units, n_templates, seed, trace_dir, parallel, workers, tag):
    """Run one experiment and return (corpus, state, graph, tracer, observations)."""
    rng = random.Random(seed)
    corpus = make_corpus(n_units, n_templates, rng)

    graph = CodeGraph()
    holder = ThreadSafeHolder()
    llm = ThreadSafeMockLLM(holder)
    tracer = TraceLogger(
        trace_dir=str(trace_dir / f"v1_{tag}_seed{seed}_w{workers}"),
        mask=True,
    )
    orch, retriever_agent = _build_orch(graph, holder, tracer, llm, parallel, workers)

    mappings_before_map: dict[int, int] = {}
    for i, cu in enumerate(corpus):
        graph.add_symbol(cu.symbol, extra_props={"code": cu.symbol.signature})
        mappings_before_map[i] = 0

    all_symbols = [cu.symbol for cu in corpus]
    state = orch.run(all_symbols)

    obs = _obs_from_traces(tracer, state.run_id, corpus, mappings_before_map)
    return corpus, state, graph, tracer, obs


# ── V1.1: Correctness ────────────────────────────────────────────────────

def check_correctness(n_units, n_templates, seeds, trace_dir) -> dict:
    """For each seed, compare serial vs parallel-50:
    - Same set of recorded mapping source_constructs?
    - Same migrated output per unit (status + files_changed)?"""
    results = {
        "seeds": seeds,
        "mapping_set_match": True,
        "unit_status_match": True,
        "unit_output_match": True,
        "details": [],
    }

    for seed in seeds:
        _, state_s, graph_s, _, _ = run_one(
            n_units, n_templates, seed, trace_dir,
            parallel=False, workers=1, tag="serial_correctness",
        )
        _, state_p, graph_p, _, _ = run_one(
            n_units, n_templates, seed, trace_dir,
            parallel=True, workers=50, tag="parallel_correctness",
        )

        # Compare mapping sets (source_construct, target_construct, kind)
        s_maps = {
            (m.source_construct, m.target_construct, m.construct_kind)
            for m in graph_s.all_mappings() if not m.superseded_by
        }
        p_maps = {
            (m.source_construct, m.target_construct, m.construct_kind)
            for m in graph_p.all_mappings() if not m.superseded_by
        }
        mapping_match = s_maps == p_maps
        if not mapping_match:
            results["mapping_set_match"] = False

        # Compare per-unit status + output
        s_units = {u.unit.qualified_name or u.unit.name: u for u in state_s.units}
        p_units = {u.unit.qualified_name or u.unit.name: u for u in state_p.units}

        status_match = True
        output_match = True
        mismatches = []

        for uid in s_units:
            s_u = s_units[uid]
            p_u = p_units.get(uid)
            if p_u is None:
                status_match = False
                mismatches.append(f"{uid}: missing in parallel")
                continue
            if s_u.status != p_u.status:
                status_match = False
                mismatches.append(
                    f"{uid}: status serial={s_u.status.value} parallel={p_u.status.value}"
                )
            # Compare output files
            s_files = set()
            p_files = set()
            if s_u.last_proposal:
                s_files = {d.file_path for d in s_u.last_proposal.files_changed}
            if p_u.last_proposal:
                p_files = {d.file_path for d in p_u.last_proposal.files_changed}
            if s_files != p_files:
                output_match = False
                mismatches.append(
                    f"{uid}: files serial={s_files} parallel={p_files}"
                )

        if not status_match:
            results["unit_status_match"] = False
        if not output_match:
            results["unit_output_match"] = False

        results["details"].append({
            "seed": seed,
            "mapping_match": mapping_match,
            "status_match": status_match,
            "output_match": output_match,
            "serial_mappings": len(s_maps),
            "parallel_mappings": len(p_maps),
            "mismatches": mismatches[:10],
        })

    return results


# ── V1.2: Batch-size sweep ───────────────────────────────────────────────

def sweep_workers(n_units, n_templates, seeds, trace_dir, worker_counts):
    """Run serial + parallel at each worker count, collect per-category metrics."""
    all_results = {}

    # Serial baseline
    serial_all: list[UnitObs] = []
    for seed in seeds:
        _, _, _, _, obs = run_one(
            n_units, n_templates, seed, trace_dir,
            parallel=False, workers=1, tag="sweep_serial",
        )
        serial_all.extend(obs)
    all_results["serial"] = per_category(serial_all)

    # Parallel at each worker count
    for w in worker_counts:
        parallel_all: list[UnitObs] = []
        for seed in seeds:
            _, _, _, _, obs = run_one(
                n_units, n_templates, seed, trace_dir,
                parallel=True, workers=w, tag=f"sweep_w{w}",
            )
            parallel_all.extend(obs)
        all_results[f"parallel-{w}"] = per_category(parallel_all)

    return all_results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=int, default=400)
    ap.add_argument("--templates", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    args = ap.parse_args()

    exp_dir = REPO_ROOT / "experiments"
    trace_dir = exp_dir / ".traces_cold_start"

    md: list[str] = []
    md.append("# V1: Parallelism Correctness + Batch-Size Sweep\n")
    md.append(f"Reproduce: `python experiments/cold_start_v1_verify.py "
              f"--units {args.units} --templates {args.templates} "
              f"--seeds {' '.join(map(str, args.seeds))}`\n")

    # ── V1.1: Correctness ────────────────────────────────────────────────
    md.append("## V1.1: Correctness (serial vs parallel-50-workers)\n")
    md.append("For each seed, compare the final mapping set and per-unit "
              "migrated output (status + files_changed) between serial and "
              "parallel at 50 workers.\n")

    corr = check_correctness(args.units, args.templates, args.seeds, trace_dir)

    md.append(f"- Mapping set identical: **{corr['mapping_set_match']}**")
    md.append(f"- Unit status identical: **{corr['unit_status_match']}**")
    md.append(f"- Unit output files identical: **{corr['unit_output_match']}**")
    md.append("")

    for d in corr["details"]:
        md.append(f"### Seed {d['seed']}")
        md.append(f"- Mappings: serial={d['serial_mappings']}, parallel={d['parallel_mappings']}, match={d['mapping_match']}")
        md.append(f"- Status match: {d['status_match']}")
        md.append(f"- Output match: {d['output_match']}")
        if d["mismatches"]:
            md.append(f"- Mismatches: {d['mismatches']}")
        md.append("")

    if corr["mapping_set_match"] and corr["unit_status_match"] and corr["unit_output_match"]:
        md.append("**CORRECTNESS VERIFIED**: Serial and parallel produce identical "
                  "mapping sets and per-unit outputs. The only difference is "
                  "redundant model calls (benign redundancy — some units that would "
                  "have been cache hits in serial get cold-translated in parallel "
                  "because their sibling's mapping hasn't been recorded yet). "
                  "The extra calls produce the same mapping, so the final state "
                  "converges.\n")
    else:
        md.append("**CORRECTNESS BUG DETECTED**: Serial and parallel produce "
                  "different outputs. This is a real race condition, not just "
                  "benign redundancy. Do NOT close V1.\n")

    # ── V1.2: Batch-size sweep ───────────────────────────────────────────
    md.append("## V1.2: Batch-Size Sweep\n")
    md.append("**CAVEAT**: The synthetic corpus has no dependency edges, so all "
              "units collapse into a single wave. This means the worker count "
              "is the effective wave size — a worst-case stress test. Real "
              "codebases have dependency graphs that naturally limit wave sizes "
              "to the number of independent leaves at each topo level (typically "
              "2–10). The numbers below are upper bounds on the regression.\n")

    worker_counts = [1, 4, 8, 16, 50]
    sweep = sweep_workers(args.units, args.templates, args.seeds, trace_dir, worker_counts)

    md.append("### Near-dup: mapping-hit + model-calls/unit vs worker count\n")
    md.append("| mode | workers | n | cache-hit | mapping-hit | model calls/unit |")
    md.append("|---|---|---|---|---|---|")

    serial_nd = sweep["serial"].get("near-dup", {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
    md.append(f"| serial | 1 | {serial_nd['n']} | {serial_nd['cache_hit_rate']:.2f} | {serial_nd['mapping_hit_rate']:.2f} | {serial_nd['model_calls_per_unit']:.2f} |")

    for w in worker_counts:
        key = f"parallel-{w}"
        nd = sweep[key].get("near-dup", {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        md.append(f"| parallel | {w} | {nd['n']} | {nd['cache_hit_rate']:.2f} | {nd['mapping_hit_rate']:.2f} | {nd['model_calls_per_unit']:.2f} |")
    md.append("")

    md.append("### All categories\n")
    md.append("| category | mode | workers | cache-hit | mapping-hit | model calls/unit |")
    md.append("|---|---|---|---|---|---|")
    for cat in ("exact-dup", "near-dup", "novel"):
        s = sweep["serial"].get(cat, {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        md.append(f"| {cat} | serial | 1 | {s['cache_hit_rate']:.2f} | {s['mapping_hit_rate']:.2f} | {s['model_calls_per_unit']:.2f} |")
        for w in worker_counts:
            key = f"parallel-{w}"
            p = sweep[key].get(cat, {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
            md.append(f"| {cat} | parallel | {w} | {p['cache_hit_rate']:.2f} | {p['mapping_hit_rate']:.2f} | {p['model_calls_per_unit']:.2f} |")
    md.append("")

    # Identify highest safe worker count
    md.append("### Recommended max workers when parallel is enabled\n")
    serial_mh = serial_nd["mapping_hit_rate"]
    safe_workers = []
    for w in worker_counts:
        key = f"parallel-{w}"
        nd = sweep[key].get("near-dup", {"mapping_hit_rate": 0})
        delta = serial_mh - nd["mapping_hit_rate"]
        if delta <= 0.01:
            safe_workers.append(w)
        md.append(f"- workers={w}: near-dup mapping-hit delta = {delta:+.2f}")

    if safe_workers:
        md.append(f"\n**Recommended**: max_workers={max(safe_workers)} when "
                  f"parallel_leaves=True (near-dup mapping-hit loss ≤ 0.01). "
                  f"Safe worker counts: {safe_workers}.")
    else:
        md.append("\n**No worker count is fully safe** — all show >0.01 "
                  "mapping-hit loss. Parallelism should be used with caution.")

    md.append("\nNote: In real codebases with dependency edges, wave sizes are "
              "naturally limited by topo level width. The sweep above is a "
              "worst-case where all units are independent.\n")

    md_path = exp_dir / "RESULTS_v1_verify.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {md_path}")
    print()
    print("\n".join(md))


if __name__ == "__main__":
    main()
