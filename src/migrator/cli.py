"""CLI entry point for the Graph-RAG migration harness.

Commands:
    observe  — Watch human migrations, build graph + translation memory
    migrate  — Run the autonomous migration loop
    eval     — Evaluate a migration run
    graph    — Inspect the code property graph
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .analyzer import CodeAnalyzer
from .config import Config
from .contracts import SymbolRef
from .eval.evaluator import Evaluator
from .gates import ApprovalGate, RiskAssessor
from .graph.code_graph import CodeGraph
from .llm.client import LLMClient, EmbeddingClient
from .observe.observer import MigrationObserver
from .orchestration.graph import OrchestrationGraph
from .retrieval.hybrid import Retriever
from .sandbox.verifier import SandboxVerifier
from .state import StateStore
from .agents.planner import Planner
from .agents.retriever_agent import RetrieverAgent
from .agents.coder import Coder
from .agents.executor import Executor
from .agents.reviewer import Reviewer
from .observability import TraceLogger

console = Console()


def _load_config(config_path: str | None) -> Config:
    if config_path:
        return Config.from_yaml(config_path)
    # Try default locations
    for p in ["config.yaml", "Code-migration-rag/config.yaml"]:
        if Path(p).exists():
            return Config.from_yaml(p)
    return Config()


def _build_graph(config: Config) -> CodeGraph:
    return CodeGraph(use_neo4j=False, neo4j_config=config.neo4j)


def _build_llm(config: Config) -> LLMClient:
    return LLMClient(cheap=config.models.cheap, strong=config.models.strong)


def _build_embedder(config: Config) -> EmbeddingClient:
    return EmbeddingClient(config.models.embedding)


@click.group()
@click.option("--config", "-c", default=None, help="Path to config.yaml")
@click.pass_context
def main(ctx: click.Context, config: str | None) -> None:
    """Graph-RAG Code Migration Harness."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = _load_config(config)


@main.command()
@click.option("--source", required=True, help="Source codebase directory")
@click.option("--target", required=True, help="Target (migrated) codebase directory")
@click.option("--lang", default="python", help="Source language")
@click.option("--target-lang", default="typescript", help="Target language")
@click.pass_context
def observe(ctx: click.Context, source: str, target: str, lang: str, target_lang: str) -> None:
    """Observe human migrations and build the graph + translation memory."""
    config: Config = ctx.obj["config"]
    graph = _build_graph(config)
    embedder = _build_embedder(config)

    observer = MigrationObserver(
        graph=graph,
        source_language=lang,
        target_language=target_lang,
        embed_client=embedder,
    )

    console.print(f"[bold blue]Observing migrations:[/] {source} → {target}")
    mappings = observer.observe_directory(source, target)

    console.print(f"\n[bold green]Built graph:[/] {graph.backend} backend")
    console.print(f"  Nodes: {len(graph.all_nodes())}")
    console.print(f"  Mappings recorded: {len(mappings)}")

    # Index mappings for retrieval
    retriever = Retriever(graph=graph, embed_fn=embedder.embed)
    retriever.index_mappings(mappings)

    # Save graph state
    graph_data = {
        "nodes": [
            {"id": n.id, "label": n.label, "properties": n.properties}
            for n in graph.all_nodes()
        ],
        "mappings": [
            {
                "id": m.id,
                "source_construct": m.source_construct[:200],
                "target_construct": m.target_construct[:200],
                "construct_kind": m.construct_kind,
                "source_language": m.source_language,
                "target_language": m.target_language,
            }
            for m in graph.all_mappings()
        ],
    }
    out_path = Path("graph_state.json")
    out_path.write_text(json.dumps(graph_data, indent=2, default=str))
    console.print(f"\n  Saved graph state to {out_path}")


@main.command()
@click.option("--source", required=True, help="Source codebase directory")
@click.option("--target", required=True, help="Target output directory")
@click.option("--lang", default="python", help="Source language")
@click.option("--target-lang", default="typescript", help="Target language")
@click.option("--graph-state", default="graph_state.json", help="Pre-built graph state")
@click.pass_context
def migrate(ctx: click.Context, source: str, target: str, lang: str, target_lang: str, graph_state: str) -> None:
    """Run the autonomous migration loop."""
    config: Config = ctx.obj["config"]
    graph = _build_graph(config)
    embedder = _build_embedder(config)
    llm = _build_llm(config)

    # Load pre-built graph if available
    gs_path = Path(graph_state)
    if gs_path.exists():
        console.print(f"[dim]Loading graph state from {gs_path}...[/]")

    # Analyze source code
    analyzer = CodeAnalyzer(language=lang)
    console.print(f"[bold blue]Analyzing source:[/] {source}")
    symbols, relations = analyzer.analyze_directory(source)
    console.print(f"  Found {len(symbols)} symbols, {len(relations)} relations")

    # Build graph
    for sym in symbols:
        sym.language = lang
        graph.add_symbol(sym, extra_props={"code": sym.signature})

    # Index code for retrieval
    retriever = Retriever(
        graph=graph,
        embed_fn=embedder.embed,
        dense_weight=config.retrieval.dense_weight,
        bm25_weight=config.retrieval.bm25_weight,
        top_k_hybrid=config.retrieval.top_k_hybrid,
        top_k_rerank=config.retrieval.top_k_rerank,
        graph_expansion_depth=config.retrieval.graph_expansion_depth,
        context_budget_tokens=config.retrieval.context_budget_tokens,
        min_neighbors=config.retrieval.min_neighbors,
    )
    for sym in symbols:
        code = sym.signature or sym.name
        retriever.index_code(sym, code)

    # Index existing mappings
    mappings = graph.all_mappings()
    if mappings:
        retriever.index_mappings(mappings)
        console.print(f"  Loaded {len(mappings)} existing mappings")

    # Build agents
    risk_assessor = RiskAssessor(high_risk_patterns=config.risk_policy.high_risk_patterns)
    gate = ApprovalGate(
        require_approval=config.risk_policy.require_approval,
        auto_merge_low_risk=config.risk_policy.auto_merge_low_risk,
    )
    state_store = StateStore()
    trace_logger = TraceLogger(
        trace_dir=config.observability.trace_dir,
        mask=config.observability.mask_secrets,
    )
    sandbox = SandboxVerifier(config.sandbox, target_dir=target)

    planner = Planner(graph)
    retriever_agent = RetrieverAgent(retriever)
    coder = Coder(llm, risk_assessor, source_language=lang, target_language=target_lang)
    executor = Executor(sandbox)
    reviewer = Reviewer(graph)

    orch = OrchestrationGraph(
        planner=planner,
        retriever=retriever_agent,
        coder=coder,
        executor=executor,
        reviewer=reviewer,
        gate=gate,
        state_store=state_store,
        trace_logger=trace_logger,
        max_retries=config.orchestration.max_retries,
        retry_escalation_model=config.orchestration.retry_escalation_model,
        source_language=lang,
        target_language=target_lang,
    )

    console.print(f"\n[bold blue]Starting migration:[/] {len(symbols)} units")
    console.print(f"  Max retries: {config.orchestration.max_retries}")
    console.print(f"  Risk policy: {'strict' if config.risk_policy.require_approval else 'lenient'}")

    state = orch.run(symbols)

    # Print summary
    summary = state_store.summary(state.run_id)
    console.print(f"\n[bold green]Migration complete![/]")
    table = Table(title="Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    for k, v in sorted(summary.items()):
        table.add_row(str(k), str(v))
    console.print(table)

    # Evaluate
    evaluator = Evaluator(trace_logger)
    result = evaluator.evaluate_run(state)
    console.print(f"\n[bold]Evaluation:[/]")
    console.print(f"  Autonomous rate: {result.autonomous_rate:.1%}")
    console.print(f"  Test pass rate: {result.test_pass_rate:.1%}")
    console.print(f"  Mapping hit rate: {result.mapping_hit_rate:.1%}")
    console.print(f"  Escalation rate: {result.escalation_rate:.1%}")
    console.print(f"  Avg retries/unit: {result.avg_retries_per_unit:.1f}")
    console.print(f"  Cost/unit: ${result.cost_per_unit:.4f}")

    # Save traces summary
    trace_summary = trace_logger.summary(state.run_id)
    console.print(f"\n  Traces saved to: {config.observability.trace_dir}")


@main.command()
@click.option("--testset", default="tests/cases.yaml", help="Test set YAML path")
@click.pass_context
def eval(ctx: click.Context, testset: str) -> None:
    """Run evaluation against a test set."""
    config: Config = ctx.obj["config"]
    cases = Evaluator.load_testset(testset)
    console.print(f"[bold blue]Loaded test set:[/] {len(cases)} cases from {testset}")
    for i, case in enumerate(cases):
        console.print(f"  {i+1}. {case.get('name', 'unnamed')} — {case.get('category', 'unknown')}")


@main.command()
@click.option("--graph-state", default="graph_state.json", help="Graph state file")
@click.pass_context
def graph(ctx: click.Context, graph_state: str) -> None:
    """Inspect the code property graph."""
    gs_path = Path(graph_state)
    if not gs_path.exists():
        console.print(f"[red]No graph state found at {gs_path}[/]")
        return
    data = json.loads(gs_path.read_text())
    console.print(f"[bold blue]Code Property Graph[/]")
    console.print(f"  Nodes: {len(data.get('nodes', []))}")
    console.print(f"  Mappings: {len(data.get('mappings', []))}")

    table = Table(title="Mappings")
    table.add_column("ID", style="dim")
    table.add_column("Kind", style="cyan")
    table.add_column("Source", style="white")
    table.add_column("Target", style="green")
    for m in data.get("mappings", []):
        table.add_row(
            m.get("id", "")[:8],
            m.get("construct_kind", ""),
            m.get("source_construct", "")[:60],
            m.get("target_construct", "")[:60],
        )
    console.print(table)


@main.command()
@click.option("--run-id", default=None, help="Run ID to inspect (omit to list runs)")
@click.option("--unit", default=None, help="Filter by unit id")
@click.option("--step", default=None, help="Filter by step (retrieve|translate|verify|record|escalate|cache_hit)")
@click.pass_context
def traces(ctx: click.Context, run_id: str | None, unit: str | None, step: str | None) -> None:
    """Inspect traces of a past run (loaded from disk)."""
    config: Config = ctx.obj["config"]
    logger = TraceLogger(trace_dir=config.observability.trace_dir)

    if run_id is None:
        runs = logger.list_runs()
        if not runs:
            console.print(f"[yellow]No traces found in {config.observability.trace_dir}[/]")
            return
        console.print("[bold blue]Runs with traces:[/]")
        for r in runs:
            console.print(f"  {r}")
        return

    entries = logger.load_run(run_id)
    if unit:
        entries = [e for e in entries if e.unit_id == unit]
    if step:
        entries = [e for e in entries if e.step == step]
    if not entries:
        console.print(f"[yellow]No traces for run {run_id}[/]")
        return

    table = Table(title=f"Traces — run {run_id}")
    table.add_column("Time", style="dim")
    table.add_column("Unit", style="cyan")
    table.add_column("Step", style="white")
    table.add_column("Model", style="dim")
    table.add_column("Cost", style="green")
    table.add_column("Summary", style="white")
    total_cost = 0.0
    for e in entries:
        total_cost += e.cost
        table.add_row(
            e.timestamp.strftime("%H:%M:%S"),
            e.unit_id[:20],
            e.step,
            e.model[:24],
            f"${e.cost:.4f}" if e.cost else "-",
            e.result_summary[:70],
        )
    console.print(table)
    console.print(f"  Total cost: ${total_cost:.4f} across {len(entries)} steps")


if __name__ == "__main__":
    main()
