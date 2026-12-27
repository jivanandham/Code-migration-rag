"""CLI entry point for the Graph-RAG migration harness.

Commands:
    observe  — Watch human migrations, build graph + translation memory
    migrate  — Run the autonomous migration loop
    eval     — Evaluate a migration run
    graph    — Inspect the code property graph
"""
from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Callable

import click
from rich.console import Console
from rich.table import Table

from .analyzer import CodeAnalyzer
from .config import Config
from .contracts import Mapping, PatchProposal, UnitStatus
from .eval.evaluator import Evaluator
from .gates import ApprovalGate, RiskAssessor
from .graph.code_graph import CodeGraph
from .graph.store import GraphStateError, load_mappings, save_graph_state
from .languages import LanguageError, all_languages, get_language, register_custom
from .llm.client import LLMClient, EmbeddingClient
from .observe.observer import MigrationObserver
from .orchestration.graph import OrchestrationGraph
from .retrieval.hybrid import Retriever
from .sandbox.runner import SandboxError
from .sandbox.verifier import SandboxVerifier
from .sandbox.workspace import TargetWorkspace
from .state import StateStore
from .agents.planner import Planner
from .agents.retriever_agent import RetrieverAgent
from .agents.code_reviewer import CodeReviewer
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


def _ask_approval(target: str) -> Callable[[PatchProposal], bool]:
    """Show a high-risk change on the terminal and ask before writing it."""
    workspace = TargetWorkspace(target)

    def ask(proposal: PatchProposal) -> bool:
        console.print(f"\n[bold yellow]High-risk change:[/] {proposal.unit.qualified_name}")
        for reason in proposal.risk_reasons:
            console.print(f"  - {reason}", markup=False)
        for d in proposal.files_changed:
            before = workspace.read(d.file_path) or ""
            after = "" if d.change_type == "delete" else d.content
            for line in difflib.unified_diff(
                before.splitlines(), after.splitlines(), d.file_path, d.file_path, lineterm="",
            ):
                console.print(line, markup=False, highlight=False)
        return click.confirm("Write this change to the target?", default=False)

    return ask


def _build_llm(config: Config) -> LLMClient:
    return LLMClient(cheap=config.models.cheap, strong=config.models.strong)


def _build_embedder(config: Config) -> EmbeddingClient:
    return EmbeddingClient(config.models.embedding)


def _language(ctx: click.Context, param: click.Parameter, value: str) -> str:
    try:
        return get_language(value).name
    except LanguageError as e:
        raise click.BadParameter(str(e))


@click.group()
@click.option("--config", "-c", default=None, help="Path to config.yaml")
@click.pass_context
def main(ctx: click.Context, config: str | None) -> None:
    """Graph-RAG Code Migration Harness."""
    ctx.ensure_object(dict)
    try:
        ctx.obj["config"] = _load_config(config)
        register_custom(ctx.obj["config"].languages)
    except (LanguageError, ValueError) as e:
        raise click.ClickException(f"Problem in the configuration: {e}")


@main.command()
@click.option("--source", required=True, help="Source codebase directory")
@click.option("--target", required=True, help="Target (migrated) codebase directory")
@click.option("--lang", default="python", callback=_language, help="Source language (see `mig languages`)")
@click.option("--target-lang", default="typescript", callback=_language, help="Target language (see `mig languages`)")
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

    out_path = Path("graph_state.json")
    save_graph_state(graph, out_path)
    console.print(f"\n  Saved graph state to {out_path}")


@main.command()
@click.option("--source", required=True, help="Source codebase directory")
@click.option("--target", required=True, help="Target output directory")
@click.option("--lang", default="python", callback=_language, help="Source language (see `mig languages`)")
@click.option("--target-lang", default="typescript", callback=_language, help="Target language (see `mig languages`)")
@click.option("--graph-state", default="graph_state.json", help="Pre-built graph state")
@click.pass_context
def migrate(ctx: click.Context, source: str, target: str, lang: str, target_lang: str, graph_state: str) -> None:
    """Run the autonomous migration loop."""
    config: Config = ctx.obj["config"]
    graph = _build_graph(config)
    embedder = _build_embedder(config)
    llm = _build_llm(config)

    # Fail before spending anything on model calls
    sandbox = SandboxVerifier(config.sandbox, target_dir=target, target_language=target_lang)
    if config.sandbox.mode == "docker":
        console.print(f"[dim]Preparing the {get_language(target_lang).title} sandbox (the first time takes a few minutes)...[/]")
    else:
        console.print("[bold red]Sandbox mode is local: model-written code runs directly on this machine[/]")
    try:
        sandbox.prepare()
    except SandboxError as e:
        raise click.ClickException(str(e))

    # Load what `mig observe` learned
    gs_path = Path(graph_state)
    learned: list[Mapping] = []
    if gs_path.exists():
        try:
            learned = load_mappings(gs_path)
        except GraphStateError as e:
            raise click.ClickException(str(e))
        for mapping in learned:
            graph.record_mapping(mapping)
        console.print(f"  Loaded {len(learned)} learned mappings from {gs_path}")

    # Analyze source code
    analyzer = CodeAnalyzer(language=lang)
    console.print(f"[bold blue]Analyzing source:[/] {source}")
    symbols, relations = analyzer.analyze_directory(source)
    units = analyzer.migration_units(symbols)
    if not units:
        raise click.ClickException(f"No {lang} code found in {source}")

    # Build graph
    for unit in units:
        graph.add_symbol(unit, extra_props={
            "file_imports": analyzer.file_imports.get(unit.file_path, ""),
        })
    edges = graph.link_relations(units, relations)
    console.print(f"  Found {len(units)} units to migrate, {edges} dependencies between them")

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
    for unit in units:
        retriever.index_code(unit, unit.code)
    retriever.index_mappings(learned)

    # Build agents
    risk_assessor = RiskAssessor(high_risk_patterns=config.risk_policy.high_risk_patterns)
    gate = ApprovalGate(
        require_approval=config.risk_policy.require_approval,
        auto_merge_low_risk=config.risk_policy.auto_merge_low_risk,
        approval_callback=_ask_approval(target) if sys.stdin.isatty() else None,
    )
    state_dir = Path(config.observability.trace_dir) / "state"
    state_store = StateStore(persist_dir=str(state_dir))
    trace_logger = TraceLogger(
        trace_dir=config.observability.trace_dir,
        mask=config.observability.mask_secrets,
    )

    planner = Planner(graph)
    retriever_agent = RetrieverAgent(retriever)
    coder = Coder(llm, risk_assessor, source_language=lang, target_language=target_lang)
    executor = Executor(sandbox)
    reviewer = Reviewer(graph)
    code_reviewer = CodeReviewer(
        llm, source_language=lang, target_language=target_lang,
        model_tier=config.review.model_tier, workspace=sandbox.workspace,
        use_model=config.review.enabled,
    )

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
        code_reviewer=code_reviewer,
        workspace=sandbox.workspace,
    )

    console.print(f"\n[bold blue]Starting migration:[/] {len(units)} units")
    console.print(f"  Max retries: {config.orchestration.max_retries}")
    console.print(f"  Risk policy: {'strict' if config.risk_policy.require_approval else 'lenient'}")
    review_mode = f"{config.review.model_tier} model" if config.review.enabled else "rule checks only"
    console.print(f"  Code review: {review_mode}")

    state = orch.run(units)

    # Print summary
    summary = state_store.summary(state.run_id)
    not_migrated = [u for u in state.units if u.status != UnitStatus.MIGRATED]
    if not_migrated:
        console.print(f"\n[bold yellow]Finished: {len(not_migrated)} of {len(state.units)} units need a human[/]")
    else:
        console.print("\n[bold green]Migration complete![/]")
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

    if not_migrated:
        console.print("\n[bold]Not migrated:[/]")
        for u in not_migrated:
            unit_id = u.unit.qualified_name or u.unit.name
            steps = trace_logger.query(run_id=state.run_id, unit_id=unit_id)
            reason = steps[-1].result_summary if steps else u.status.value
            console.print(f"  {unit_id}: {reason}", markup=False)
            if u.last_review and not u.last_review.approved:
                for issue in u.last_review.issues:
                    console.print(f"    review [{issue.severity}] {issue.description}", markup=False)

    console.print(f"\n  Traces saved to: {config.observability.trace_dir}")
    console.print(f"  Proposals, including unapplied ones: {state_dir / f'run_{state.run_id}.json'}")


@main.command()
def languages() -> None:
    """List the supported languages."""
    table = Table(title="Languages")
    table.add_column("Use with --lang", style="cyan")
    table.add_column("Language")
    table.add_column("Files", style="dim")
    table.add_column("Convert from")
    table.add_column("Convert to")
    for lang in all_languages():
        table.add_row(
            lang.name, lang.title, " ".join(lang.extensions), "yes",
            "[green]yes[/]" if lang.toolchain else "needs a toolchain in config.yaml",
        )
    console.print(table)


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
@click.option("--step", default=None, help="Filter by step (retrieve|translate|code_review|verify|promote|record|escalate|cache_hit)")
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
