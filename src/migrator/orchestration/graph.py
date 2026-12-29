"""Orchestration graph: explicit, mostly deterministic control flow.

The model proposes; surrounding code decides. Agentic reasoning is used only
for the translation step; sequencing and gating are code.

Graph:
    Planner → Retriever → Coder → CodeReviewer → Executor (throwaway copy)
                            ↑          │             ├── on_pass → approval gate → write to target → record
                            ├──────────┘ rejected    │
                            └────────────────────────┘ tests failed
    Retries exhausted, or no usable review verdict → escalate to human
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from ..agents.code_reviewer import CodeReviewer
from ..agents.coder import Coder, suggest_target_path
from ..agents.executor import Executor
from ..agents.planner import Planner
from ..agents.retriever_agent import RetrieverAgent
from ..agents.reviewer import Reviewer
from ..contracts import (
    Diff,
    Mapping,
    MappingRef,
    MigrationState,
    PatchProposal,
    RetrievedContext,
    ReviewReport,
    ReviewStatus,
    SymbolRef,
    TestReport,
    UnitState,
    UnitStatus,
)
from ..gates import ApprovalGate
from ..llm.client import LLMError, MalformedOutputError
from ..observability import TraceLogger
from ..sandbox.workspace import TargetWorkspace
from ..state import StateStore


class RunStopped(Exception):
    """The user asked to stop. Raised between steps, never during a write."""


class OrchestrationGraph:
    """Coordinates the multi-agent migration loop.

    Every hand-off carries an explicit contract. The Executor treats tests —
    not the plan, not any agent — as ground truth.
    """

    def __init__(
        self,
        planner: Planner,
        retriever: RetrieverAgent,
        coder: Coder,
        executor: Executor,
        reviewer: Reviewer,
        gate: ApprovalGate,
        state_store: StateStore,
        trace_logger: TraceLogger,
        max_retries: int = 3,
        retry_escalation_model: bool = True,
        source_language: str = "",
        target_language: str = "",
        parallel_leaves: bool = False,
        max_workers: int = 4,
        code_reviewer: CodeReviewer | None = None,
        workspace: TargetWorkspace | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop: threading.Event | None = None,
        source_dir: str = "",
        target_dir: str = "",
    ) -> None:
        self.planner = planner
        self.retriever = retriever
        self.coder = coder
        self.executor = executor
        self.reviewer = reviewer
        self.gate = gate
        self.state = state_store
        self.tracer = trace_logger
        self.max_retries = max_retries
        self.retry_escalation_model = retry_escalation_model
        self.source_language = source_language
        self.target_language = target_language
        self.parallel_leaves = parallel_leaves
        self.max_workers = max_workers
        self.code_reviewer = code_reviewer
        # Where accepted patches are written. Without one, nothing is written.
        self.workspace = workspace
        self._targets_of: dict[str, set[str]] = {}  # source file -> target files written for it
        self._stop = stop
        self._dirs = {"source_dir": source_dir, "target_dir": target_dir}
        self._on_event = on_event
        if on_event is not None:
            state_store.listener = lambda unit: on_event({"type": "unit", "unit": unit})
            trace_logger.listener = lambda entry: on_event({"type": "step_done", "entry": entry})

    def run(
        self,
        units: list[SymbolRef],
        resume_state: MigrationState | None = None,
    ) -> MigrationState:
        """Run the full migration loop over all units.

        Pass `resume_state` (a loaded MigrationState) to resume a crashed run:
        units already MIGRATED are skipped, making the loop idempotent.
        """
        # Plan: topological sort, leaves first
        ordered = self.planner.plan(units)
        if resume_state is not None:
            state = resume_state
        else:
            state = self.state.init_run(
                source_language=self.source_language,
                target_language=self.target_language,
                units=ordered,
                dependencies=self.planner.graph.dependencies(ordered),
                **self._dirs,
            )
        self._emit(type="run", state=state)

        try:
            self._run_units(ordered, state)
        except RunStopped:
            for u in self.state.pending_units(state.run_id):
                if u.status == UnitStatus.IN_PROGRESS:
                    self._set_status(state.run_id, u.unit, UnitStatus.PENDING)
        self.state.finish(state.run_id)
        return state

    def _run_units(self, ordered: list[SymbolRef], state: MigrationState) -> None:
        if self.parallel_leaves:
            self._run_parallel(ordered, state)
        else:
            for unit in ordered:
                unit_id = unit.qualified_name or unit.name
                if unit_id in state.migrated_units:
                    continue  # already done (resume / idempotency)
                self._migrate_unit(unit, state.run_id)

    def _emit(self, **event: Any) -> None:
        if self._on_event is not None:
            self._on_event(event)

    def _begin(self, run_id: str, unit_id: str, step: str, attempt: int = 0) -> None:
        """Announce a step. A requested stop takes effect here, between steps."""
        if self._stop is not None and self._stop.is_set():
            raise RunStopped
        self._emit(type="step_started", unit_id=unit_id, step=step, attempt=attempt)

    def _set_status(self, run_id: str, unit: SymbolRef, status: UnitStatus, **details: Any) -> None:
        self.state.update_unit(run_id, unit.qualified_name or unit.name, status=status, **details)
        self.planner.graph.set_status(unit, status.value)

    def _run_parallel(self, ordered: list[SymbolRef], state: MigrationState) -> None:
        """Execute independent leaves concurrently, processing each topo level
        as a wave. Within a wave, all units have their dependencies satisfied
        and can run in parallel. State, graph, and retrieval are thread-safe."""
        remaining = list(ordered)
        while remaining:
            # Pick the next wave: units whose dependencies are all migrated
            wave: list[SymbolRef] = []
            skip: set[str] = set()
            for unit in remaining:
                unit_id = unit.qualified_name or unit.name
                if unit_id in state.migrated_units:
                    skip.add(unit_id)
                    continue
                deps = self._get_dependencies(unit)
                if all(
                    (d.qualified_name or d.name) in state.migrated_units
                    for d in deps
                ):
                    wave.append(unit)

            remaining = [
                u for u in remaining
                if (u.qualified_name or u.name) not in skip
                and u not in wave
            ]

            if not wave:
                # No progress — escalate remaining as blocked
                for unit in remaining:
                    unit_id = unit.qualified_name or unit.name
                    self.state.mark_escalated(state.run_id, unit_id)
                break

            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(self._migrate_unit, unit, state.run_id): unit
                    for unit in wave
                }
                for fut in as_completed(futures):
                    fut.result()  # propagate exceptions

    def _get_dependencies(self, unit: SymbolRef) -> list[SymbolRef]:
        """Get the units that this unit depends on (calls/imports)."""
        node_id = self.planner.graph._symbol_id(unit)
        edges = self.planner.graph.get_edges(unit)
        deps: list[SymbolRef] = []
        for edge in edges:
            if edge.relation in ("calls", "imports", "depends_on"):
                if edge.target == node_id:
                    # This unit is depended on by edge.source
                    continue
                node = self.planner.graph._mem.get_node(edge.target)
                if node:
                    deps.append(SymbolRef(
                        name=node.properties.get("name", ""),
                        kind=node.properties.get("kind", ""),
                        file_path=node.properties.get("file", ""),
                        qualified_name=node.properties.get("qualified_name", ""),
                    ))
        return deps

    def _migrate_unit(self, unit: SymbolRef, run_id: str) -> None:
        """Process a single unit through the full loop."""
        unit_id = unit.qualified_name or unit.name
        self._begin(run_id, unit_id, "retrieve")
        self._set_status(run_id, unit, UnitStatus.IN_PROGRESS)

        # Translation-memory cache: an identical construct migrated before is
        # reused, not re-generated. Verification still runs — tests stay the
        # ground truth even for cached patches.
        cached = self._try_cache(unit, run_id)
        if cached is not None and self.code_reviewer is not None:
            review_ctx = RetrievedContext(
                unit=unit, source_code=self.planner.graph.construct_of(unit),
                target_files=self._current_target_files(unit),
            )
            if not self._review(unit, review_ctx, cached, run_id).approved:
                cached = None
        if cached is not None:
            report = self._verify(cached, run_id, unit_id)
            self._record_mapping_outcomes(cached, report)
            if report.passed:
                self._on_pass(unit, cached, report, run_id)
                return
            # Cache replay failed verification — fall through to fresh translate

        # Retrieve context
        ctx = self._retrieve(unit, run_id)

        # Check if a single unit's own source exceeds the budget (M4)
        from ..retrieval.hybrid import estimate_tokens
        node = self.planner.graph.find_node(unit)
        original_code = node.properties.get("code", "") if node else ""
        ctx.target_files = self._current_target_files(unit)
        source_tokens = estimate_tokens(original_code or ctx.source_code) + sum(
            estimate_tokens(c) for c in ctx.target_files.values()
        )
        budget = getattr(self.retriever, "retriever", self.retriever).context_budget_tokens
        if source_tokens > budget or original_code.strip() not in ctx.source_code:
            # Never translate from truncated source: the rest would be lost
            self._escalate(
                unit, run_id,
                [f"Oversized unit: source and target code ({source_tokens} tokens) does not fit the budget ({budget} tokens); "
                 "raise retrieval.context_budget_tokens or split the file"],
                prefix="Early escalation",
            )
            return

        # Similarity-tier reuse: prepend close-but-not-identical mappings as
        # strong few-shot context. We keep them separate in the trace so the
        # Coder can link mapping IDs and confidence updates remain correct.
        ctx = self._augment_with_similar_mappings(unit, ctx)

        # Early escalation for cold, high-risk units. If we have no memory
        # support (exact cache, similar mappings, or retrieved mappings) and
        # the unit is already flagged high-risk, escalate immediately.
        has_memory = bool(
            ctx.mappings or getattr(ctx, "_similar_mappings", [])
        )
        cold_and_risky, risk_reasons = self._cold_and_risky(unit, has_memory)
        if cold_and_risky:
            self._escalate(unit, run_id, risk_reasons)
            return

        # Translate + verify loop with retries
        model_tier = "cheap"
        complexity = self.planner.classify_complexity(unit)
        if complexity == "idiomatic":
            model_tier = "strong"

        last_report: TestReport | None = None
        last_review: ReviewReport | None = None
        last_error = ""
        problem = ""  # why the latest attempt failed, for the human who takes over
        for attempt in range(self.max_retries):
            # Escalate to strong model on retry
            if attempt > 0 and self.retry_escalation_model:
                model_tier = "strong"

            try:
                proposal = self._translate(
                    unit, ctx, model_tier, run_id, attempt,
                    previous_failure=last_report, previous_review=last_review,
                    previous_error=last_error,
                )
            except MalformedOutputError as e:
                # Costs this unit an attempt, never the whole run. Earlier test
                # or review feedback still applies, so it is kept.
                last_error = str(e)[:500]
                problem = "unusable model reply"
                self._log_unusable_reply(unit, e, model_tier, run_id, attempt)
                continue
            except LLMError as e:
                # The client already retried; another attempt would fail as well
                self._escalate(unit, run_id, [str(e)[:300]], prefix="Model call failed")
                return
            last_error = ""
            # A second agent checks the change before anything is applied
            last_report = last_review = None
            if self.code_reviewer is not None:
                review = self._review(unit, ctx, proposal, run_id)
                if not review.approved:
                    self.state.update_unit(
                        run_id, unit_id, retry_count=attempt + 1, last_proposal=proposal,
                    )
                    if review.status == ReviewStatus.ERROR:
                        self._escalate(unit, run_id, [review.summary], prefix="Code review unavailable")
                        return
                    last_review = review
                    problem = "rejected by code review"
                    continue

            report = self._verify(proposal, run_id, unit_id)
            self._record_mapping_outcomes(proposal, report)

            if report.passed:
                self._on_pass(unit, proposal, report, run_id)
                return

            # Record failed attempt; feed the failure back into the next retry
            last_report = report
            problem = "the compile check or tests failed"
            self.state.update_unit(
                run_id, unit_id,
                retry_count=attempt + 1,
                last_proposal=proposal,
                last_test_report=report,
            )

        # Retries exhausted — escalate to human
        self._on_exhausted(unit, run_id, problem)

    def _try_cache(self, unit: SymbolRef, run_id: str) -> PatchProposal | None:
        """Exact-match translation-memory lookup — skip the model call entirely."""
        source_construct = self.planner.graph.construct_of(unit)
        mapping = self.reviewer.graph.find_exact_mapping(
            source_construct,
            source_language=self.source_language,
            target_language=self.target_language,
        )
        if mapping is None:
            return None
        raw_diffs = mapping.metadata.get("files_changed") or []
        if not raw_diffs or not self._can_replay(mapping, unit, raw_diffs):
            return None  # nothing replayable
        unit_id = unit.qualified_name or unit.name
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="cache_hit",
            model="cache",
            result_summary=f"Reused an earlier translation (mapping {mapping.id})",
        )
        return PatchProposal(
            unit=unit,
            files_changed=[Diff(**d) for d in raw_diffs],
            mappings_used=[MappingRef(
                mapping_id=mapping.id,
                source_construct=mapping.source_construct,
                target_construct=mapping.target_construct,
                similarity=1.0,
            )],
            rationale=f"Replayed from translation memory (mapping {mapping.id})",
            model_used="cache",
            from_cache=True,
        )

    def _can_replay(self, mapping: Mapping, unit: SymbolRef, raw_diffs: list[dict]) -> bool:
        """Whether replaying stored files is safe for the real target.

        Stored diffs hold whole files at the paths of the original unit. For a
        unit from another file they would go to the wrong place, and over an
        existing file they would drop code added since. Such mappings still
        reach the Coder as examples."""
        if self.workspace is None:
            return True
        source = mapping.source_symbol
        if source is None or source.file_path != unit.file_path:
            return False
        try:
            return all(
                self.workspace.read(d["file_path"]) in (None, d["content"]) for d in raw_diffs
            )
        except ValueError:
            return False

    def _current_target_files(self, unit: SymbolRef) -> dict[str, str]:
        """Target files that already hold code from this unit's source file."""
        if self.workspace is None:
            return {}
        paths = {suggest_target_path(unit.file_path, self.target_language)}
        paths |= self._targets_of.get(unit.file_path, set())
        files: dict[str, str] = {}
        for path in sorted(p for p in paths if p):
            content = self.workspace.read(path)
            if content is not None:
                files[path] = content
        return files

    def _review(
        self, unit: SymbolRef, ctx: RetrievedContext, proposal: PatchProposal, run_id: str,
    ) -> ReviewReport:
        assert self.code_reviewer is not None
        unit_id = unit.qualified_name or unit.name
        self._begin(run_id, unit_id, "code_review")
        review = self.code_reviewer.review(unit, ctx, proposal)
        self.state.add_unit_cost(run_id, unit_id, review.cost, model=review.model_used)
        self.state.update_unit(run_id, unit_id, last_review=review)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="code_review",
            model=review.model_used,
            prompt_version=review.prompt_version,
            tokens_in=review.tokens_in,
            tokens_out=review.tokens_out,
            cost=review.cost,
            result_summary=f"{review.status.value}: {review.summary}",
            metadata={"issues": [i.model_dump() for i in review.issues]},
        )
        return review

    def _record_mapping_outcomes(self, proposal: PatchProposal, report: TestReport) -> None:
        """Feed verify outcomes back into mapping confidence (deterministic)."""
        for mu in proposal.mappings_used:
            if mu.mapping_id:
                self.reviewer.graph.update_mapping_outcome(mu.mapping_id, report.passed)

    def _retrieve(self, unit: SymbolRef, run_id: str) -> RetrievedContext:
        unit_id = unit.qualified_name or unit.name
        node = self.planner.graph.find_node(unit)
        ctx = self.retriever.retrieve(unit, node.properties.get("code", "") if node else "")
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="retrieve",
            tools_called=["retrieve_mappings", "get_neighbors"],
            result_summary=f"Found {len(ctx.neighbors)} related units and {len(ctx.mappings)} past translations",
            metadata={
                "neighbors": [n.qualified_name or n.name for n in ctx.neighbors],
                "mappings": [{"id": m.id, "kind": m.construct_kind, "confidence": m.confidence,
                              "source": m.source_construct[:300], "target": m.target_construct[:300]}
                             for m in ctx.mappings],
                "tokens": ctx.token_count,
            },
        )
        return ctx

    def _translate(
        self,
        unit: SymbolRef,
        ctx: RetrievedContext,
        model_tier: str,
        run_id: str,
        attempt: int,
        previous_failure: TestReport | None = None,
        previous_review: ReviewReport | None = None,
        previous_error: str = "",
    ) -> PatchProposal:
        unit_id = unit.qualified_name or unit.name
        self._begin(run_id, unit_id, "translate", attempt)
        proposal = self.coder.translate(
            unit, ctx, model_tier=model_tier, previous_failure=previous_failure,
            previous_review=previous_review, previous_error=previous_error,
        )
        # Cost accounting: every model call is charged to the unit and run
        if proposal.cost or proposal.model_used:
            self.state.add_unit_cost(run_id, unit_id, proposal.cost, model=proposal.model_used)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="translate",
            model=proposal.model_used,
            prompt_version=proposal.prompt_version,
            tokens_in=proposal.tokens_in,
            tokens_out=proposal.tokens_out,
            cost=proposal.cost,
            retries=attempt,
            result_summary=f"Proposed {', '.join(c.file_path for c in proposal.files_changed) or 'no change'}"
                           + (" (high risk)" if proposal.high_risk else ""),
        )
        self.state.update_unit(run_id, unit_id, last_proposal=proposal)
        return proposal

    def _log_unusable_reply(
        self, unit: SymbolRef, error: MalformedOutputError, model_tier: str, run_id: str, attempt: int,
    ) -> None:
        unit_id = unit.qualified_name or unit.name
        resp = error.response
        model = f"{model_tier}:{resp.model}" if resp else model_tier
        cost = resp.cost if resp else 0.0
        self.state.add_unit_cost(run_id, unit_id, cost, model=model)
        self.state.update_unit(run_id, unit_id, retry_count=attempt + 1)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="translate",
            model=model,
            tokens_in=resp.tokens_in if resp else 0,
            tokens_out=resp.tokens_out if resp else 0,
            cost=cost,
            retries=attempt,
            result_summary=f"Unusable reply: {error}",
        )

    def _verify(self, proposal: PatchProposal, run_id: str, unit_id: str) -> TestReport:
        self._begin(run_id, unit_id, "verify")
        report = self.executor.execute(proposal)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="verify",
            tools_called=["run_tests"],
            result_summary="Compiled and passed the tests" if report.passed
            else "Failed: " + (", ".join(t.name.replace("_", " ") for t in report.tests if t.status.value in ("fail", "error")) or "not verified"),
            test_report=report,
        )
        return report

    def _on_pass(
        self,
        unit: SymbolRef,
        proposal: PatchProposal,
        report: TestReport,
        run_id: str,
    ) -> None:
        unit_id = unit.qualified_name or unit.name

        # Approval gate for high-risk diffs
        if self.reviewer.should_gate(proposal):
            self._begin(run_id, unit_id, "review")
            self.state.update_unit(run_id, unit_id, last_proposal=proposal, last_test_report=report)
            approved, message = self.gate.check(proposal)
            self.tracer.log_step(
                run_id=run_id,
                unit_id=unit_id,
                step="review",
                result_summary=f"Gate: {message}",
            )
            if not approved:
                self._set_status(
                    run_id, unit, UnitStatus.ESCALATED,
                    confirmation_status="rejected" if self.gate.approval_callback else "pending",
                    last_proposal=proposal,
                    last_test_report=report,
                )
                return

        # Reviewed, tested and approved: only now does the target change
        if self.workspace is not None:
            self.workspace.promote(proposal.files_changed)
            paths = [d.file_path for d in proposal.files_changed]
            self._targets_of.setdefault(unit.file_path, set()).update(
                d.file_path for d in proposal.files_changed if d.change_type != "delete"
            )
            self.tracer.log_step(
                run_id=run_id, unit_id=unit_id, step="promote",
                result_summary=f"Wrote {', '.join(paths)}",
            )
            self.planner.graph.link_targets(unit, paths)

        # Review: record mapping into translation memory
        mapping = self.reviewer.review_and_record(
            proposal, report,
            source_language=self.source_language,
            target_language=self.target_language,
        )
        self.planner.graph.link_mapping(unit, mapping.id)
        # Mid-run learning: index the new mapping immediately so later units
        # in this run can retrieve it
        if not proposal.from_cache:
            self.retriever.index_mappings([mapping])
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="record",
            result_summary=f"Saved as an example for later units (mapping {mapping.id})",
        )

        self.state.mark_migrated(run_id, unit_id)
        self._set_status(
            run_id, unit, UnitStatus.MIGRATED,
            last_proposal=proposal,
            last_test_report=report,
            confirmation_status="approved",
        )

    def _augment_with_similar_mappings(
        self,
        unit: SymbolRef,
        ctx: RetrievedContext,
    ) -> RetrievedContext:
        """Prepend close-but-not-identical mappings from the translation memory."""
        source_construct = self.planner.graph.construct_of(unit)
        similar = self.reviewer.graph.find_similar_mappings(
            source_construct,
            source_language=self.source_language,
            target_language=self.target_language,
            top_n=3,
            min_similarity=0.4,
        )
        if not similar:
            ctx._similar_mappings = []  # type: ignore[attr-defined]
            return ctx

        # Avoid duplicating mappings already retrieved by hybrid search
        existing_ids = {m.id for m in ctx.mappings}
        new_mappings: list[Mapping] = []
        for m, sim in similar:
            if m.id in existing_ids:
                continue
            new_mappings.append(m)
            ctx.retrieval_scores[f"mapping_{m.id}"] = sim

        ctx._similar_mappings = new_mappings  # type: ignore[attr-defined]
        # Prepend: strongest signal first
        ctx.mappings = new_mappings + ctx.mappings
        return ctx

    def _has_memory(self, unit: SymbolRef) -> bool:
        """Check whether the graph has any learned mappings at all."""
        return len(self.reviewer.graph.all_mappings()) > 0

    def _cold_and_risky(
        self,
        unit: SymbolRef,
        ctx_has_memory: bool,
    ) -> tuple[bool, list[str]]:
        """Return True if the unit is cold and pre-translation high-risk."""
        if ctx_has_memory or self._has_memory(unit):
            return False, []
        high_risk, reasons = self.coder.risk_assessor.assess_unit(unit)
        return high_risk, reasons

    def _escalate(
        self, unit: SymbolRef, run_id: str, reasons: list[str],
        prefix: str = "Early escalation: cold + high-risk",
    ) -> None:
        unit_id = unit.qualified_name or unit.name
        self.state.mark_escalated(run_id, unit_id)
        self.planner.graph.set_status(unit, UnitStatus.ESCALATED.value)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="escalate",
            result_summary=f"{prefix} ({', '.join(reasons)})",
        )

    def _on_exhausted(self, unit: SymbolRef, run_id: str, problem: str = "") -> None:
        unit_id = unit.qualified_name or unit.name
        self.state.mark_escalated(run_id, unit_id)
        self.planner.graph.set_status(unit, UnitStatus.ESCALATED.value)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="escalate",
            result_summary=f"Needs a human after {self.max_retries} attempts. Last problem: {problem}",
        )
