"""P0: Measure the cold-start curve of the translation memory.

Drives the REAL orchestration loop (CodeGraph, Retriever, Coder, Reviewer,
exact-match cache, mid-run indexing, confidence updates) over a synthetic
corpus with a controlled duplication distribution. Only the LLM and the
sandbox verifier are mocked (deterministic), so the curve measures the
memory/retrieval machinery itself, not model quality.

Corpus model (seeded, reproducible):
  - K construct templates with Zipf-distributed popularity (real codebases
    repeat a small number of construct shapes very often).
  - Each unit is one of:
      exact-dup : identical signature to its template  -> cache-hit candidate
                  after the template's first verified migration
      near-dup  : same name, perturbed params          -> exact-cache MISS,
                  retrieval (mapping few-shot) candidate
      novel     : unique name and signature            -> cold path

Metrics per unit, in processing order:
  - cache_hit      : proposal served from translation memory (no model call)
  - mapping_hit    : retrieval returned >=1 learned mapping as context
  - model_calls    : LLM invocations for the unit (0 if cached)

Outputs:
  - experiments/cold_start_curve.csv        (per-bin rates, all seeds)
  - experiments/RESULTS_cold_start.md       (summary + ASCII curve)

Usage:
  python experiments/cold_start_curve.py [--units 400] [--templates 60]
      [--seeds 1 2 3] [--bin 25]
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass, field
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


# ── Synthetic corpus ─────────────────────────────────────────────────────

VERBS = ["parse", "load", "save", "convert", "validate", "render", "fetch",
         "merge", "split", "format", "encode", "decode", "filter", "map"]
NOUNS = ["config", "user", "order", "invoice", "report", "session", "token",
         "payload", "schema", "record", "event", "metric", "cache", "queue"]


@dataclass
class CorpusUnit:
    symbol: SymbolRef
    category: str  # exact-dup | near-dup | novel
    template_idx: int  # -1 for novel


def make_corpus(
    n_units: int,
    n_templates: int,
    rng: random.Random,
    p_exact: float = 0.45,
    p_near: float = 0.35,
    zipf_s: float = 1.1,
) -> list[CorpusUnit]:
    """Generate units with Zipf-weighted template reuse."""
    templates: list[tuple[str, str]] = []  # (name, signature)
    used_names: set[str] = set()
    while len(templates) < n_templates:
        name = f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}_{rng.randint(0, 999)}"
        if name in used_names:
            continue
        used_names.add(name)
        params = ", ".join(f"arg{i}" for i in range(rng.randint(1, 3)))
        templates.append((name, f"def {name}({params}):"))

    weights = [1.0 / (t + 1) ** zipf_s for t in range(n_templates)]

    units: list[CorpusUnit] = []
    for i in range(n_units):
        roll = rng.random()
        if roll < p_exact:
            t = rng.choices(range(n_templates), weights=weights)[0]
            name, sig = templates[t]
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/mod{t}.py",
                    qualified_name=f"u{i}.{name}", signature=sig,
                ),
                category="exact-dup", template_idx=t,
            ))
        elif roll < p_exact + p_near:
            t = rng.choices(range(n_templates), weights=weights)[0]
            name, _ = templates[t]
            params = ", ".join(f"p{rng.randint(0, 99)}_{j}" for j in range(rng.randint(1, 3)))
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/mod{t}.py",
                    qualified_name=f"u{i}.{name}", signature=f"def {name}({params}):",
                ),
                category="near-dup", template_idx=t,
            ))
        else:
            name = f"novel_{i}_{rng.randint(0, 9999)}"
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/novel{i}.py",
                    qualified_name=f"u{i}.{name}", signature=f"def {name}(x):",
                ),
                category="novel", template_idx=-1,
            ))
    return units


# ── Deterministic mocks (LLM + verifier only) ────────────────────────────

class _Holder:
    """Shares the last retrieved context between the instrumented retriever
    and the mock LLM, so mappings_used echoes real retrieved mappings and the
    Coder's mapping-id linking + confidence updates run for real."""
    ctx: RetrievedContext | None = None


class InstrumentedRetriever(RetrieverAgent):
    def __init__(self, retriever: Retriever, holder: _Holder) -> None:
        super().__init__(retriever)
        self.holder = holder
        self.last_mapping_count = 0

    def retrieve(self, unit: SymbolRef, unit_code: str = "") -> RetrievedContext:
        ctx = super().retrieve(unit, unit_code)
        self.holder.ctx = ctx
        self.last_mapping_count = len(ctx.mappings)
        return ctx


class _MockModel:
    model = "mock"


class MockLLM:
    cheap = _MockModel()
    strong = _MockModel()

    def __init__(self, holder: _Holder) -> None:
        self.holder = holder
        self.call_count = 0

    def complete_json(self, messages, model_tier="cheap", max_retries=3):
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


class PassVerifier:
    """Deterministic always-pass verifier (isolates memory dynamics from
    model quality). Real runs use SandboxVerifier; noted as a limitation."""

    def apply(self, proposal: PatchProposal) -> None:
        pass

    def run_tests(self) -> TestReport:
        return TestReport(
            passed=True, compile_ok=True, typecheck_ok=True, verified=True,
            tests=[TestResult(name="synthetic", status=TestStatus.PASS)],
        )


# ── Experiment ───────────────────────────────────────────────────────────

@dataclass
class UnitObs:
    index: int
    category: str
    mappings_before: int
    cache_hit: bool
    mapping_hit: bool
    model_calls: int


def run_experiment(n_units: int, n_templates: int, seed: int, trace_dir: Path) -> list[UnitObs]:
    rng = random.Random(seed)
    corpus = make_corpus(n_units, n_templates, rng)

    graph = CodeGraph()
    holder = _Holder()
    retriever_agent = InstrumentedRetriever(
        Retriever(graph=graph, embed_fn=None), holder,
    )
    llm = MockLLM(holder)
    coder = Coder(llm, RiskAssessor(), "python", "typescript")
    orch = OrchestrationGraph(
        planner=Planner(graph),
        retriever=retriever_agent,
        coder=coder,
        executor=Executor(PassVerifier()),
        reviewer=Reviewer(graph),
        gate=ApprovalGate(require_approval=False),
        state_store=StateStore(),
        trace_logger=TraceLogger(trace_dir=str(trace_dir / f"seed{seed}"), mask=True),
        max_retries=2,
        source_language="python",
        target_language="typescript",
    )

    observations: list[UnitObs] = []
    for i, cu in enumerate(corpus):
        graph.add_symbol(cu.symbol, extra_props={"code": cu.symbol.signature})
        mappings_before = len([m for m in graph.all_mappings() if not m.superseded_by])
        holder.ctx = None
        retriever_agent.last_mapping_count = 0
        calls_before = llm.call_count

        state = orch.run([cu.symbol])

        unit_state = state.units[0]
        proposal = unit_state.last_proposal
        observations.append(UnitObs(
            index=i,
            category=cu.category,
            mappings_before=mappings_before,
            cache_hit=bool(proposal and proposal.from_cache),
            mapping_hit=retriever_agent.last_mapping_count > 0,
            model_calls=llm.call_count - calls_before,
        ))
    return observations


# ── Reporting ────────────────────────────────────────────────────────────

def binned(obs: list[UnitObs], bin_size: int) -> list[dict]:
    rows = []
    for start in range(0, len(obs), bin_size):
        chunk = obs[start:start + bin_size]
        rows.append({
            "bin_start": start,
            "bin_end": start + len(chunk) - 1,
            "mappings_at_start": chunk[0].mappings_before,
            "cache_hit_rate": sum(o.cache_hit for o in chunk) / len(chunk),
            "mapping_hit_rate": sum(o.mapping_hit for o in chunk) / len(chunk),
            "model_calls_per_unit": sum(o.model_calls for o in chunk) / len(chunk),
        })
    return rows


def sparkline(values: list[float], width: int = 40) -> str:
    blocks = " ▁▂▃▄▅▆▇█"
    return "".join(blocks[min(8, int(v * 8.999))] for v in values[:width])


def per_category(obs: list[UnitObs]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cat in ("exact-dup", "near-dup", "novel"):
        sub = [o for o in obs if o.category == cat]
        if not sub:
            continue
        out[cat] = {
            "n": len(sub),
            "cache_hit_rate": sum(o.cache_hit for o in sub) / len(sub),
            "mapping_hit_rate": sum(o.mapping_hit for o in sub) / len(sub),
            "model_calls_per_unit": sum(o.model_calls for o in sub) / len(sub),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=int, default=400)
    ap.add_argument("--templates", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    ap.add_argument("--bin", type=int, default=25)
    args = ap.parse_args()

    exp_dir = REPO_ROOT / "experiments"
    trace_dir = exp_dir / ".traces_cold_start"

    all_rows: list[dict] = []
    all_obs: dict[int, list[UnitObs]] = {}
    for seed in args.seeds:
        obs = run_experiment(args.units, args.templates, seed, trace_dir)
        all_obs[seed] = obs
        for row in binned(obs, args.bin):
            row["seed"] = seed
            all_rows.append(row)

    csv_path = exp_dir / "cold_start_curve.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "seed", "bin_start", "bin_end", "mappings_at_start",
            "cache_hit_rate", "mapping_hit_rate", "model_calls_per_unit",
        ])
        writer.writeheader()
        writer.writerows(all_rows)

    # Average across seeds per bin
    n_bins = (args.units + args.bin - 1) // args.bin
    avg_bins = []
    for b in range(n_bins):
        rows = [r for r in all_rows if r["bin_start"] == b * args.bin]
        avg_bins.append({
            "bin_start": b * args.bin,
            "cache_hit_rate": sum(r["cache_hit_rate"] for r in rows) / len(rows),
            "mapping_hit_rate": sum(r["mapping_hit_rate"] for r in rows) / len(rows),
            "model_calls_per_unit": sum(r["model_calls_per_unit"] for r in rows) / len(rows),
        })

    flat_obs = [o for obs in all_obs.values() for o in obs]
    cats = per_category(flat_obs)

    md: list[str] = []
    md.append("# Cold-Start Curve (P0)\n")
    md.append(f"Reproduce: `python experiments/cold_start_curve.py --units {args.units} "
              f"--templates {args.templates} --seeds {' '.join(map(str, args.seeds))} --bin {args.bin}`\n")
    md.append("Real orchestration loop (cache, retrieval, mid-run indexing, confidence "
              "updates); deterministic mock LLM + always-pass verifier. "
              f"{args.units} units/seed, {args.templates} Zipf-weighted templates, "
              "mix: 45% exact-dup / 35% near-dup / 20% novel.\n")

    md.append("## Curve (averaged over seeds, per bin of "
              f"{args.bin} units)\n")
    md.append("| units seen | cache-hit rate | mapping-hit rate | model calls/unit |")
    md.append("|---|---|---|---|")
    for r in avg_bins:
        md.append(f"| {r['bin_start']}–{r['bin_start'] + args.bin - 1} "
                  f"| {r['cache_hit_rate']:.2f} | {r['mapping_hit_rate']:.2f} "
                  f"| {r['model_calls_per_unit']:.2f} |")
    md.append("")
    md.append("```")
    md.append("cache-hit   " + sparkline([r["cache_hit_rate"] for r in avg_bins]))
    md.append("mapping-hit " + sparkline([r["mapping_hit_rate"] for r in avg_bins]))
    md.append("```\n")

    md.append("## Per-category (all seeds pooled)\n")
    md.append("| category | n | cache-hit | mapping-hit | model calls/unit |")
    md.append("|---|---|---|---|---|")
    for cat, s in cats.items():
        md.append(f"| {cat} | {s['n']} | {s['cache_hit_rate']:.2f} "
                  f"| {s['mapping_hit_rate']:.2f} | {s['model_calls_per_unit']:.2f} |")
    md.append("")

    overall_cache = sum(o.cache_hit for o in flat_obs) / len(flat_obs)
    overall_mapping = sum(o.mapping_hit for o in flat_obs) / len(flat_obs)
    first_bin = avg_bins[0]
    last_bin = avg_bins[-1]
    md.append("## Headline numbers\n")
    md.append(f"- Overall cache-hit rate: **{overall_cache:.2f}**")
    md.append(f"- Overall mapping-hit rate: **{overall_mapping:.2f}**")
    md.append(f"- Cache-hit, first bin → last bin: "
              f"**{first_bin['cache_hit_rate']:.2f} → {last_bin['cache_hit_rate']:.2f}**")
    md.append(f"- Mapping-hit, first bin → last bin: "
              f"**{first_bin['mapping_hit_rate']:.2f} → {last_bin['mapping_hit_rate']:.2f}**")
    md.append(f"- Model calls/unit, first bin → last bin: "
              f"**{first_bin['model_calls_per_unit']:.2f} → {last_bin['model_calls_per_unit']:.2f}**")
    md.append("")
    md.append("## Limitations\n")
    md.append("- Verifier always passes: the curve isolates memory/retrieval dynamics; "
              "real verify failures would slow confidence growth, not change the shape.")
    md.append("- BM25-only retrieval (no embeddings): mapping-hit is a lower bound "
              "for near-dups whose names differ (single-token identifiers don't match).")
    md.append("- Novel units by construction never hit cache; their mapping-hit rate "
              "measures pure retrieval spill-over.")

    md_path = exp_dir / "RESULTS_cold_start.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    print("\n".join(md))


if __name__ == "__main__":
    main()
