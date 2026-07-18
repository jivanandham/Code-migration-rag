"""V1: Measure the impact of wave-based parallelism on mid-run learning.

Runs the same cold-start curve as cold_start_curve.py but processes units in
parallel waves (batch_size at a time). Units within the same wave start before
their siblings record mappings — the locks prevent corruption but NOT stale
reads. This script quantifies the delta.

Uses trace entries (not shared counters) for per-unit metrics so concurrent
units are properly attributed.

Outputs per-category table for serial vs parallel, and the delta.
"""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from migrator.agents.coder import Coder
from migrator.agents.executor import Executor
from migrator.agents.planner import Planner
from migrator.agents.retriever_agent import RetrieverAgent
from migrator.agents.reviewer import Reviewer
from migrator.contracts import (
    PatchProposal,
    RetrievedContext,
    SymbolRef,
    TestReport,
    TestResult,
    TestStatus,
)
from migrator.gates import ApprovalGate, RiskAssessor
from migrator.graph.code_graph import CodeGraph
from migrator.observability import TraceLogger
from migrator.orchestration.graph import OrchestrationGraph
from migrator.retrieval.hybrid import Retriever
from migrator.state import StateStore

from cold_start_curve import (
    CorpusUnit, make_corpus, _Holder, InstrumentedRetriever,
    MockLLM, PassVerifier, UnitObs, per_category,
)


def _obs_from_traces(
    tracer: TraceLogger, run_id: str, corpus: list[CorpusUnit],
    mappings_before_map: dict[int, int],
) -> list[UnitObs]:
    """Build per-unit observations from trace entries, not shared counters."""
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


def run_serial(
    n_units: int, n_templates: int, seed: int, trace_dir: Path,
) -> list[UnitObs]:
    """Serial baseline: all units through a single orch.run() with
    parallel_leaves=False (same as cold_start_curve.py's learning loop,
    but in one run so traces share a run_id for fair comparison)."""
    rng = random.Random(seed)
    corpus = make_corpus(n_units, n_templates, rng)

    graph = CodeGraph()
    holder = _Holder()
    retriever_agent = InstrumentedRetriever(
        Retriever(graph=graph, embed_fn=None), holder,
    )
    llm = MockLLM(holder)
    coder = Coder(llm, RiskAssessor(), "python", "typescript")
    tracer = TraceLogger(trace_dir=str(trace_dir / f"v1_serial_seed{seed}"), mask=True)
    orch = OrchestrationGraph(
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
    )

    mappings_before_map: dict[int, int] = {}
    for i, cu in enumerate(corpus):
        graph.add_symbol(cu.symbol, extra_props={"code": cu.symbol.signature})
        mappings_before_map[i] = 0  # all start with 0 mappings

    all_symbols = [cu.symbol for cu in corpus]
    state = orch.run(all_symbols)

    return _obs_from_traces(tracer, state.run_id, corpus, mappings_before_map)


def run_parallel(
    n_units: int, n_templates: int, seed: int, trace_dir: Path,
    batch_size: int = 4,
) -> list[UnitObs]:
    """Parallel: process all units through parallel_leaves=True. Units in the
    same wave start concurrently and cannot see siblings' just-recorded mappings."""
    rng = random.Random(seed)
    corpus = make_corpus(n_units, n_templates, rng)

    graph = CodeGraph()
    holder = _Holder()
    retriever_agent = InstrumentedRetriever(
        Retriever(graph=graph, embed_fn=None), holder,
    )
    llm = MockLLM(holder)
    coder = Coder(llm, RiskAssessor(), "python", "typescript")
    tracer = TraceLogger(trace_dir=str(trace_dir / f"v1_parallel_seed{seed}"), mask=True)
    orch = OrchestrationGraph(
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
        parallel_leaves=True,
        max_workers=batch_size,
    )

    # Add all symbols upfront (as the planner would)
    mappings_before_map: dict[int, int] = {}
    for i, cu in enumerate(corpus):
        graph.add_symbol(cu.symbol, extra_props={"code": cu.symbol.signature})
        mappings_before_map[i] = 0  # all start with 0 mappings

    all_symbols = [cu.symbol for cu in corpus]
    state = orch.run(all_symbols)

    return _obs_from_traces(tracer, state.run_id, corpus, mappings_before_map)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=int, default=400)
    ap.add_argument("--templates", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    exp_dir = REPO_ROOT / "experiments"
    trace_dir = exp_dir / ".traces_cold_start"

    serial_all: list[UnitObs] = []
    parallel_all: list[UnitObs] = []

    for seed in args.seeds:
        serial_obs = run_serial(args.units, args.templates, seed, trace_dir)
        parallel_obs = run_parallel(args.units, args.templates, seed, trace_dir, args.batch_size)
        serial_all.extend(serial_obs)
        parallel_all.extend(parallel_obs)

    serial_cats = per_category(serial_all)
    parallel_cats = per_category(parallel_all)

    md: list[str] = []
    md.append("# V1: Parallelism Impact on Mid-Run Learning\n")
    md.append(f"Reproduce: `python experiments/cold_start_parallel.py "
              f"--units {args.units} --templates {args.templates} "
              f"--seeds {' '.join(map(str, args.seeds))} "
              f"--batch-size {args.batch_size}`\n")
    md.append(f"Concurrent workers: **{args.batch_size}**. "
              f"{args.units} units/seed, {args.templates} templates, "
              f"seeds: {args.seeds}.\n")
    md.append("Metrics from per-unit trace entries (not shared counters), so "
              "concurrent units are properly attributed.\n")

    md.append("## Per-category comparison\n")
    md.append("| category | mode | n | cache-hit | mapping-hit | model calls/unit |")
    md.append("|---|---|---|---|---|---|")
    for cat in ("exact-dup", "near-dup", "novel"):
        s = serial_cats.get(cat, {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        p = parallel_cats.get(cat, {"n": 0, "cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        md.append(f"| {cat} | serial | {s['n']} | {s['cache_hit_rate']:.2f} | {s['mapping_hit_rate']:.2f} | {s['model_calls_per_unit']:.2f} |")
        md.append(f"| {cat} | parallel | {p['n']} | {p['cache_hit_rate']:.2f} | {p['mapping_hit_rate']:.2f} | {p['model_calls_per_unit']:.2f} |")
    md.append("")

    md.append("## Delta (parallel - serial)\n")
    md.append("| category | cache-hit Δ | mapping-hit Δ | model calls Δ |")
    md.append("|---|---|---|---|")
    for cat in ("exact-dup", "near-dup", "novel"):
        s = serial_cats.get(cat, {"cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        p = parallel_cats.get(cat, {"cache_hit_rate": 0, "mapping_hit_rate": 0, "model_calls_per_unit": 0})
        dc = p["cache_hit_rate"] - s["cache_hit_rate"]
        dm = p["mapping_hit_rate"] - s["mapping_hit_rate"]
        dmc = p["model_calls_per_unit"] - s["model_calls_per_unit"]
        md.append(f"| {cat} | {dc:+.2f} | {dm:+.2f} | {dmc:+.2f} |")
    md.append("")

    s_cache = sum(o.cache_hit for o in serial_all) / len(serial_all)
    p_cache = sum(o.cache_hit for o in parallel_all) / len(parallel_all)
    s_map = sum(o.mapping_hit for o in serial_all) / len(serial_all)
    p_map = sum(o.mapping_hit for o in parallel_all) / len(parallel_all)
    s_mc = sum(o.model_calls for o in serial_all) / len(serial_all)
    p_mc = sum(o.model_calls for o in parallel_all) / len(parallel_all)

    md.append("## Overall\n")
    md.append(f"- Serial:   cache-hit={s_cache:.2f}, mapping-hit={s_map:.2f}, model calls/unit={s_mc:.2f}")
    md.append(f"- Parallel: cache-hit={p_cache:.2f}, mapping-hit={p_map:.2f}, model calls/unit={p_mc:.2f}")
    md.append(f"- Delta:    cache-hit={p_cache - s_cache:+.2f}, mapping-hit={p_map - s_map:+.2f}, model calls={p_mc - s_mc:+.2f}")
    md.append("")

    md.append("## Verdict\n")
    regression = False
    if p_cache < s_cache - 0.01:
        md.append(f"- **REGRESSION**: cache-hit dropped {s_cache - p_cache:.2f} under parallelism.")
        regression = True
    if p_map < s_map - 0.01:
        md.append(f"- **REGRESSION**: mapping-hit dropped {s_map - p_map:.2f} under parallelism.")
        regression = True
    if p_mc > s_mc + 0.01:
        md.append(f"- **REGRESSION**: model calls/unit increased {p_mc - s_mc:.2f} under parallelism.")
        regression = True

    if regression:
        md.append("\nParallelism causes a measurable regression in mid-run learning. "
                  "It should be a conscious config knob (default OFF), with the "
                  "tradeoff stated: throughput vs. learning effectiveness.")
    else:
        md.append("No significant regression: parallelism preserves mid-run learning within tolerance.")

    md_path = exp_dir / "RESULTS_v1_parallel.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {md_path}")
    print()
    print("\n".join(md))


if __name__ == "__main__":
    main()
