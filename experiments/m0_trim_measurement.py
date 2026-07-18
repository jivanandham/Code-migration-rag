"""M0: Measure context-budget trim behaviour on the cold_start corpus.

Drives the REAL Retriever (graph, BM25, trim loop) over a synthetic corpus
with varied code sizes. Reports per-category:
  - % of units where trimming fired
  - avg neighbors dropped when it did
  - count of units that shipped OVER budget after trim loop
  - source_truncated / mappings_truncated rates

Uses the same seeded corpus as cold_start_curve.py so numbers are
reproducible. No LLM calls — only exercises retrieval + trim.

Usage:
  python experiments/m0_trim_measurement.py [--units 400] [--seeds 7 21 42]
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from migrator.contracts import Mapping, SymbolRef
from migrator.graph.code_graph import CodeGraph
from migrator.retrieval.hybrid import Retriever, estimate_tokens


# ── Corpus (same as cold_start_curve.py) ──────────────────────────────────

VERBS = ["parse", "load", "save", "convert", "validate", "render", "fetch",
         "merge", "split", "format", "encode", "decode", "filter", "map"]
NOUNS = ["config", "user", "order", "invoice", "report", "session", "token",
         "payload", "schema", "record", "event", "metric", "cache", "queue"]


@dataclass
class CorpusUnit:
    symbol: SymbolRef
    category: str  # exact-dup | near-dup | novel
    template_idx: int
    code_body: str = ""


def make_corpus(
    n_units: int,
    n_templates: int,
    rng: random.Random,
    p_exact: float = 0.45,
    p_near: float = 0.35,
    zipf_s: float = 1.1,
) -> list[CorpusUnit]:
    templates: list[tuple[str, str]] = []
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
            # Realistic code body: 50-500 lines (200-2000 chars)
            body_len = rng.randint(200, 2000)
            body = f"    # {name} body\n" + "    pass\n" * (body_len // 10)
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/mod{t}.py",
                    qualified_name=f"u{i}.{name}", signature=sig,
                ),
                category="exact-dup", template_idx=t, code_body=sig + "\n" + body,
            ))
        elif roll < p_exact + p_near:
            t = rng.choices(range(n_templates), weights=weights)[0]
            name, _ = templates[t]
            params = ", ".join(f"p{rng.randint(0, 99)}_{j}"
                               for j in range(rng.randint(1, 3)))
            sig = f"def {name}({params}):"
            body_len = rng.randint(200, 2000)
            body = f"    # {name} near-dup body\n" + "    pass\n" * (body_len // 10)
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/mod{t}.py",
                    qualified_name=f"u{i}.{name}", signature=sig,
                ),
                category="near-dup", template_idx=t, code_body=sig + "\n" + body,
            ))
        else:
            name = f"novel_{i}_{rng.randint(0, 9999)}"
            sig = f"def {name}(x):"
            # Some novel units are large (simulates complex functions)
            body_len = rng.randint(200, 5000)
            body = f"    # {name} novel body\n" + "    x += 1\n" * (body_len // 10)
            units.append(CorpusUnit(
                symbol=SymbolRef(
                    name=name, kind="function", file_path=f"src/novel{i}.py",
                    qualified_name=f"u{i}.{name}", signature=sig,
                ),
                category="novel", template_idx=-1, code_body=sig + "\n" + body,
            ))
    return units


# ── Measurement ──────────────────────────────────────────────────────────

@dataclass
class UnitTrimObs:
    """Per-unit trim observation."""
    index: int
    category: str
    source_tokens: int
    total_tokens_before: int
    total_tokens_after: int
    budget: int
    trimmed: bool
    neighbors_before: int
    neighbors_dropped: int
    source_truncated: bool
    mappings_truncated: bool
    still_over_budget: bool


def measure_trim(
    n_units: int, n_templates: int, seed: int,
    context_budget: int = 12000, min_neighbors: int = 2,
) -> list[UnitTrimObs]:
    rng = random.Random(seed)
    corpus = make_corpus(n_units, n_templates, rng)
    graph = CodeGraph()

    retriever = Retriever(
        graph=graph, embed_fn=None,
        context_budget_tokens=context_budget,
        min_neighbors=min_neighbors,
    )

    # Pre-populate graph + index all units so retrieval has something to find
    for cu in corpus:
        graph.add_symbol(cu.symbol, extra_props={"code": cu.code_body})
        retriever.index_code(cu.symbol, cu.code_body)

    # Add some dependency edges (5 random callee edges per unit)
    sym_ids = [graph._symbol_id(cu.symbol) for cu in corpus]
    for i, cu in enumerate(corpus):
        src_id = sym_ids[i]
        n_deps = min(rng.randint(2, 8), len(corpus) - 1)
        for _ in range(n_deps):
            j = rng.randint(0, len(corpus) - 1)
            if j != i:
                graph.add_relation(src_id, sym_ids[j], "calls")

    # Record some mappings so the mapping path gets exercised
    for cu in corpus[:n_templates]:
        mapping = Mapping(
            id=CodeGraph.make_mapping_id(cu.code_body[:200], "target_" + cu.symbol.name),
            source_construct=cu.code_body[:300],
            target_construct="function " + cu.symbol.name + "() { return 42; }",
            construct_kind=cu.symbol.kind,
            source_language="python",
            target_language="typescript",
        )
        graph.record_mapping(mapping)
    retriever.index_mappings(graph.all_mappings())

    # Now retrieve for each unit and record trim observations
    observations: list[UnitTrimObs] = []
    for i, cu in enumerate(corpus):
        # Clear trim log to isolate this unit's trim events
        retriever.trim_log.clear()
        source_tokens = estimate_tokens(cu.code_body)

        ctx = retriever.retrieve(cu.symbol, unit_code=cu.code_body)

        trimmed = len(retriever.trim_log) > 0
        if trimmed:
            entry = retriever.trim_log[-1]
            observations.append(UnitTrimObs(
                index=i,
                category=cu.category,
                source_tokens=source_tokens,
                total_tokens_before=entry["tokens_before"],
                total_tokens_after=entry["tokens_after"],
                budget=entry["budget"],
                trimmed=True,
                neighbors_before=entry["neighbors_before"],
                neighbors_dropped=entry["neighbors_dropped"],
                source_truncated=entry["source_truncated"],
                mappings_truncated=entry["mappings_truncated"],
                still_over_budget=entry["still_over_budget"],
            ))
        else:
            observations.append(UnitTrimObs(
                index=i,
                category=cu.category,
                source_tokens=source_tokens,
                total_tokens_before=ctx.token_count,
                total_tokens_after=ctx.token_count,
                budget=context_budget,
                trimmed=False,
                neighbors_before=len(ctx.neighbor_code),
                neighbors_dropped=0,
                source_truncated=False,
                mappings_truncated=False,
                still_over_budget=ctx.token_count > context_budget,
            ))

    return observations


# ── Reporting ────────────────────────────────────────────────────────────

def report(all_obs: list[UnitTrimObs], budget: int) -> str:
    lines: list[str] = []
    lines.append("# M0 — Context-Budget Trim Measurement\n")
    lines.append(f"Budget: **{budget}** tokens (estimate_tokens = len//4)")
    lines.append(f"Total units measured: **{len(all_obs)}**\n")

    # Overall stats
    trimmed = [o for o in all_obs if o.trimmed]
    over_budget = [o for o in all_obs if o.still_over_budget]
    lines.append("## Overall\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| Units where trimming fired | **{len(trimmed)}** ({100*len(trimmed)/len(all_obs):.1f}%) |")
    if trimmed:
        avg_dropped = sum(o.neighbors_dropped for o in trimmed) / len(trimmed)
        lines.append(f"| Avg neighbors dropped (when trimming fired) | **{avg_dropped:.1f}** |")
        src_trunc = sum(1 for o in trimmed if o.source_truncated)
        map_trunc = sum(1 for o in trimmed if o.mappings_truncated)
        lines.append(f"| Source truncated | **{src_trunc}** ({100*src_trunc/len(trimmed):.1f}% of trimmed) |")
        lines.append(f"| Mappings truncated | **{map_trunc}** ({100*map_trunc/len(trimmed):.1f}% of trimmed) |")
    lines.append(f"| Units shipped OVER budget | **{len(over_budget)}** ({100*len(over_budget)/len(all_obs):.1f}%) |")
    if over_budget:
        max_over = max(o.total_tokens_after - o.budget for o in over_budget)
        avg_over = sum(o.total_tokens_after - o.budget for o in over_budget) / len(over_budget)
        lines.append(f"| Max tokens over budget | **{max_over}** |")
        lines.append(f"| Avg tokens over budget | **{avg_over:.0f}** |")
    lines.append("")

    # Per-category breakdown
    lines.append("## Per-category breakdown\n")
    lines.append("| Category | Units | Trimmed | % Trimmed | Avg neighbors dropped | Over budget | Source trunc | Mappings trunc |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cat in ("exact-dup", "near-dup", "novel"):
        sub = [o for o in all_obs if o.category == cat]
        if not sub:
            continue
        t = [o for o in sub if o.trimmed]
        ob = [o for o in sub if o.still_over_budget]
        avg_d = sum(o.neighbors_dropped for o in t) / len(t) if t else 0
        st = sum(1 for o in t if o.source_truncated)
        mt = sum(1 for o in t if o.mappings_truncated)
        lines.append(
            f"| {cat} | {len(sub)} | {len(t)} | {100*len(t)/len(sub):.1f}% "
            f"| {avg_d:.1f} | {len(ob)} | {st} | {mt} |"
        )
    lines.append("")

    # Over-budget detail
    if over_budget:
        lines.append("## Units shipped over budget (detail)\n")
        lines.append("| Unit | Category | Tokens before | Tokens after | Budget | Over by | Source tokens |")
        lines.append("|---|---|---|---|---|---|---|")
        for o in sorted(over_budget, key=lambda x: -(x.total_tokens_after - x.budget))[:20]:
            lines.append(
                f"| u{o.index} | {o.category} | {o.total_tokens_before} "
                f"| {o.total_tokens_after} | {o.budget} "
                f"| +{o.total_tokens_after - o.budget} | {o.source_tokens} |"
            )
        lines.append("")

    # Source-alone-exceeds-budget check (M4 input)
    source_alone_over = [o for o in all_obs if o.source_tokens > budget]
    lines.append("## M4 input: units whose source alone exceeds budget\n")
    lines.append(f"Count: **{len(source_alone_over)}** / {len(all_obs)} "
                 f"({100*len(source_alone_over)/len(all_obs):.1f}%)")
    if source_alone_over:
        lines.append("")
        lines.append("| Unit | Category | Source tokens | Budget |")
        lines.append("|---|---|---|---|")
        for o in sorted(source_alone_over, key=lambda x: -x.source_tokens)[:10]:
            lines.append(f"| u{o.index} | {o.category} | {o.source_tokens} | {budget} |")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=int, default=400)
    ap.add_argument("--templates", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--min-neighbors", type=int, default=2)
    args = ap.parse_args()

    all_obs: list[UnitTrimObs] = []
    for seed in args.seeds:
        print(f"Running seed={seed} ...")
        obs = measure_trim(
            args.units, args.templates, seed,
            context_budget=args.budget,
            min_neighbors=args.min_neighbors,
        )
        all_obs.extend(obs)

    md = report(all_obs, args.budget)

    out_path = REPO_ROOT / "experiments" / "RESULTS_m0_trim.md"
    out_path.write_text(md + "\n")
    print(f"\nWrote {out_path}")
    print()
    print(md)


if __name__ == "__main__":
    main()
