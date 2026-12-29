"""Sets up and runs a migration. Shared by the command line and the web UI."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agents.code_reviewer import CodeReviewer
from .agents.coder import Coder
from .agents.executor import Executor
from .agents.planner import Planner
from .agents.retriever_agent import RetrieverAgent
from .agents.reviewer import Reviewer
from .analyzer import CodeAnalyzer
from .config import Config, ModelConfig
from .contracts import Mapping, MigrationState, PatchProposal, SymbolRef
from .gates import ApprovalGate, RiskAssessor
from .graph.code_graph import CodeGraph
from .graph.neo4j_server import connection
from .graph.store import GraphStateError, load_mappings
from .languages import get_language
from .llm.client import EmbeddingClient, LLMClient, destination, setup_problem
from .observability import TraceLogger
from .orchestration.graph import OrchestrationGraph
from .retrieval.hybrid import Retriever
from .sandbox.runner import SandboxError
from .sandbox.verifier import SandboxVerifier
from .state import StateStore

Say = Callable[[str], None]


class SetupError(Exception):
    """The migration cannot start; the message says what to do about it."""


@dataclass(frozen=True)
class Request:
    source: str
    target: str
    lang: str
    target_lang: str
    graph_state: str = "graph_state.json"


@dataclass
class Migration:
    orchestrator: OrchestrationGraph
    units: list[SymbolRef]
    graph: CodeGraph
    states: StateStore
    tracer: TraceLogger
    request: Request

    def run(self) -> MigrationState:
        try:
            return self.orchestrator.run(self.units)
        finally:
            self.graph.close()


def state_dir(config: Config) -> Path:
    return Path(config.observability.trace_dir) / "state"


# ── Models ───────────────────────────────────────────────────────────────

def describe_model(cfg: ModelConfig) -> dict[str, str]:
    if cfg.provider == "none":
        return {"model": "", "sent_to": "", "problem": "none configured"}
    problem = setup_problem(cfg)
    return {"model": cfg.model, "sent_to": "" if problem else destination(cfg), "problem": problem}


def build_llm(config: Config, say: Say) -> LLMClient:
    for tier in ("cheap", "strong"):
        info = describe_model(getattr(config.models, tier))
        if info["problem"]:
            raise SetupError(f"The {tier} model is not set up: {info['problem']}")
        say(f"{tier.capitalize()} model: {info['model']}. Code is sent to {info['sent_to']}")
    return LLMClient(cheap=config.models.cheap, strong=config.models.strong)


def build_embedder(config: Config, say: Say) -> EmbeddingClient | None:
    """None means keyword search only."""
    info = describe_model(config.models.embedding)
    if info["problem"]:
        say(f"No embedding model ({info['problem']}). Using keyword search only")
        return None
    say(f"Embedding model: {info['model']}. Code is sent to {info['sent_to']}")
    return EmbeddingClient(config.models.embedding)


def warn_embedding_errors(embedder: EmbeddingClient | None, say: Say) -> None:
    if embedder and embedder.last_error:
        say(f"Some embedding calls failed; keyword search was used instead: {embedder.last_error}")


def build_graph(config: Config, say: Say, project: str = "") -> CodeGraph:
    graph = CodeGraph(use_neo4j=config.neo4j.enabled, neo4j_config=connection(config.neo4j), project=project)
    if graph.backend == "neo4j":
        say(f"Graph database: Neo4j at {config.neo4j.uri}")
    elif config.neo4j.enabled:
        say("Neo4j is not reachable, so the graph is kept in memory only. Start it with `mig db start`")
    return graph


# ── Checks before starting ───────────────────────────────────────────────

def resolve(request: Request) -> Request:
    source, target = (Path(p).expanduser().resolve() for p in (request.source, request.target))
    if not source.is_dir():
        raise SetupError(f"The source folder {source} does not exist")
    if source == target:
        raise SetupError("Source and target are the same folder; choose a separate target")
    return Request(str(source), str(target), request.lang, request.target_lang, request.graph_state)


def checks(config: Config, request: Request) -> list[dict[str, Any]]:
    """What the UI shows before a run. Fast: builds and sends nothing."""
    results: list[dict[str, Any]] = []

    def check(name: str, test: Callable[[], str]) -> None:
        try:
            results.append({"name": name, "ok": True, "detail": test()})
        except (SetupError, SandboxError, OSError) as e:
            results.append({"name": name, "ok": False, "detail": str(e)})

    def source() -> str:
        resolved = resolve(request)
        files = CodeAnalyzer(language=request.lang).source_files(Path(resolved.source))
        title = get_language(request.lang).title
        if not files:
            raise SetupError(f"No {title} files found in {resolved.source}")
        return f"{len(files)} {title} file{'s' if len(files) != 1 else ''}"

    def verifier() -> SandboxVerifier:
        target = Path(request.target).expanduser().resolve()
        return SandboxVerifier(config.sandbox, target_dir=str(target), target_language=request.target_lang)

    def tests() -> str:
        verifier().check_target()
        return "Found" if config.sandbox.require_tests else "Not required by config.yaml"

    def models() -> str:
        lines: list[str] = []
        build_llm(config, lines.append)
        hosts = {describe_model(getattr(config.models, t))["sent_to"] for t in ("cheap", "strong", "embedding")}
        return f"Your code will be sent to {' and '.join(sorted(h for h in hosts if h))}"

    check("Source code", source)
    check("Tests in the target", tests)
    check("Sandbox", lambda: verifier().runner.check(get_language(request.target_lang)))
    check("AI models", models)
    return results


# ── Setup ────────────────────────────────────────────────────────────────

def prepare(
    config: Config,
    request: Request,
    say: Say = lambda message: None,
    approve: Callable[[PatchProposal], bool] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    stop: threading.Event | None = None,
) -> Migration:
    """Everything up to the first model call. Raises SetupError."""
    request = resolve(request)
    lang, target_lang = request.lang, request.target_lang
    llm = build_llm(config, say)
    embedder = build_embedder(config, say)

    # Fail before spending anything on model calls
    sandbox = SandboxVerifier(config.sandbox, target_dir=request.target, target_language=target_lang)
    if config.sandbox.mode == "docker":
        say(f"Preparing the {get_language(target_lang).title} sandbox (the first time takes a few minutes)...")
    else:
        say("Warning: sandbox mode is local, so model-written code runs directly on this machine")
    try:
        sandbox.prepare()
    except SandboxError as e:
        raise SetupError(str(e)) from e

    # Load what `mig observe` learned
    learned: list[Mapping] = []
    if Path(request.graph_state).exists():
        try:
            learned = load_mappings(request.graph_state)
        except GraphStateError as e:
            raise SetupError(str(e)) from e
        say(f"Loaded {len(learned)} learned mappings from {request.graph_state}")

    say(f"Analyzing source: {request.source}")
    analyzer = CodeAnalyzer(language=lang)
    symbols, relations = analyzer.analyze_directory(request.source)
    units = analyzer.migration_units(symbols)
    if not units:
        raise SetupError(f"No {lang} code found in {request.source}")

    graph = build_graph(config, say, project=f"{request.source} > {request.target}")
    graph.clear_project()
    for mapping in learned:
        graph.record_mapping(mapping)
    for unit in units:
        graph.add_symbol(unit, extra_props={"file_imports": analyzer.file_imports.get(unit.file_path, "")})
    edges = graph.link_relations(units, relations)
    say(f"Found {len(units)} units to migrate, {edges} dependencies between them")

    r = config.retrieval
    retriever = Retriever(
        graph=graph,
        embed_fn=embedder.embed if embedder else None,
        dense_weight=r.dense_weight,
        bm25_weight=r.bm25_weight,
        top_k_hybrid=r.top_k_hybrid,
        top_k_rerank=r.top_k_rerank,
        graph_expansion_depth=r.graph_expansion_depth,
        context_budget_tokens=r.context_budget_tokens,
        min_neighbors=r.min_neighbors,
    )
    for unit in units:
        retriever.index_code(unit, unit.code)
    retriever.index_mappings(learned)
    warn_embedding_errors(embedder, say)

    states = StateStore(persist_dir=str(state_dir(config)))
    tracer = TraceLogger(trace_dir=config.observability.trace_dir, mask=config.observability.mask_secrets)
    risk = RiskAssessor(high_risk_patterns=config.risk_policy.high_risk_patterns)
    orchestrator = OrchestrationGraph(
        planner=Planner(graph),
        retriever=RetrieverAgent(retriever),
        coder=Coder(llm, risk, source_language=lang, target_language=target_lang),
        executor=Executor(sandbox),
        reviewer=Reviewer(graph),
        gate=ApprovalGate(
            require_approval=config.risk_policy.require_approval,
            auto_merge_low_risk=config.risk_policy.auto_merge_low_risk,
            approval_callback=approve,
        ),
        state_store=states,
        trace_logger=tracer,
        max_retries=config.orchestration.max_retries,
        retry_escalation_model=config.orchestration.retry_escalation_model,
        source_language=lang,
        target_language=target_lang,
        code_reviewer=CodeReviewer(
            llm, source_language=lang, target_language=target_lang,
            model_tier=config.review.model_tier, workspace=sandbox.workspace,
            use_model=config.review.enabled,
        ),
        workspace=sandbox.workspace,
        on_event=on_event,
        stop=stop,
        source_dir=request.source,
        target_dir=request.target,
    )
    return Migration(orchestrator, units, graph, states, tracer, request)
