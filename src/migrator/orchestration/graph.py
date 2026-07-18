"""Orchestration graph: explicit, mostly deterministic control flow.

The model proposes; surrounding code decides. Agentic reasoning is used only
for the translation step; sequencing and gating are code.

Graph:
    Planner → Retriever → Coder → Executor
                                    ├── on_pass → Reviewer → (approval gate) → merge
                                    ├── on_fail → Coder (retry, max 3)
                                    └── on_exhausted → escalate to human
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Callable

from ..agents.coder import Coder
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
    SymbolRef,
    TestReport,
    UnitState,
    UnitStatus,
)
from ..gates import ApprovalGate
from ..observability import TraceLogger
from ..state import StateStore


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
            )

        if self.parallel_leaves:
            self._run_parallel(ordered, state)
        else:
            for unit in ordered:
                unit_id = unit.qualified_name or unit.name
                if unit_id in state.migrated_units:
                    continue  # already done (resume / idempotency)
                self._migrate_unit(unit, state.run_id)

        state.completed_at = datetime.now()
        return state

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
        self.state.update_unit(run_id, unit_id, status=UnitStatus.IN_PROGRESS)

        # Translation-memory cache: an identical construct migrated before is
        # reused, not re-generated. Verification still runs — tests stay the
        # ground truth even for cached patches.
        cached = self._try_cache(unit, run_id)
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
        source_tokens = estimate_tokens(original_code or ctx.source_code)
        budget = getattr(self.retriever, "retriever", self.retriever).context_budget_tokens
        if source_tokens > budget:
            self._escalate(unit, run_id, [f"Oversized unit: source code ({source_tokens} tokens) exceeds budget ({budget} tokens)"])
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
        for attempt in range(self.max_retries):
            # Escalate to strong model on retry
            if attempt > 0 and self.retry_escalation_model:
                model_tier = "strong"

            proposal = self._translate(unit, ctx, model_tier, run_id, attempt, previous_failure=last_report)
            report = self._verify(proposal, run_id, unit_id)
            self._record_mapping_outcomes(proposal, report)

            if report.passed:
                self._on_pass(unit, proposal, report, run_id)
                return

            # Record failed attempt; feed the failure back into the next retry
            last_report = report
            self.state.update_unit(
                run_id, unit_id,
                retry_count=attempt + 1,
                last_proposal=proposal,
                last_test_report=report,
            )

        # Retries exhausted — escalate to human
        self._on_exhausted(unit, run_id)

    def _try_cache(self, unit: SymbolRef, run_id: str) -> PatchProposal | None:
        """Exact-match translation-memory lookup — skip the model call entirely."""
        source_construct = unit.signature or unit.name
        mapping = self.reviewer.graph.find_exact_mapping(
            source_construct,
            source_language=self.source_language,
            target_language=self.target_language,
        )
        if mapping is None:
            return None
        raw_diffs = mapping.metadata.get("files_changed") or []
        if not raw_diffs:
            return None  # nothing replayable
        unit_id = unit.qualified_name or unit.name
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="cache_hit",
            model="cache",
            result_summary=f"Reused mapping {mapping.id} (confidence={mapping.confidence:.2f})",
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

    def _record_mapping_outcomes(self, proposal: PatchProposal, report: TestReport) -> None:
        """Feed verify outcomes back into mapping confidence (deterministic)."""
        for mu in proposal.mappings_used:
            if mu.mapping_id:
                self.reviewer.graph.update_mapping_outcome(mu.mapping_id, report.passed)

    def _retrieve(self, unit: SymbolRef, run_id: str) -> RetrievedContext:
        unit_id = unit.qualified_name or unit.name
        ctx = self.retriever.retrieve(unit)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="retrieve",
            tools_called=["retrieve_mappings", "get_neighbors"],
            result_summary=f"Retrieved {len(ctx.mappings)} mappings, {len(ctx.neighbors)} neighbors, {ctx.token_count} tokens",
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
    ) -> PatchProposal:
        unit_id = unit.qualified_name or unit.name
        proposal = self.coder.translate(
            unit, ctx, model_tier=model_tier, previous_failure=previous_failure,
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
            result_summary=f"Proposed {len(proposal.files_changed)} file(s), high_risk={proposal.high_risk}",
        )
        return proposal

    def _verify(self, proposal: PatchProposal, run_id: str, unit_id: str) -> TestReport:
        report = self.executor.execute(proposal)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="verify",
            tools_called=["run_tests"],
            result_summary=f"passed={report.passed}, compile={report.compile_ok}, typecheck={report.typecheck_ok}",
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

        # Review: record mapping into translation memory
        mapping = self.reviewer.review_and_record(
            proposal, report,
            source_language=self.source_language,
            target_language=self.target_language,
        )
        # Mid-run learning: index the new mapping immediately so later units
        # in this run can retrieve it
        if not proposal.from_cache:
            self.retriever.index_mappings([mapping])
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="record",
            result_summary=f"Recorded mapping {mapping.id}: {mapping.construct_kind}",
        )

        # Approval gate for high-risk diffs
        if self.reviewer.should_gate(proposal):
            approved, message = self.gate.check(proposal)
            self.tracer.log_step(
                run_id=run_id,
                unit_id=unit_id,
                step="review",
                result_summary=f"Gate: {message}",
            )
            if not approved:
                self.state.update_unit(
                    run_id, unit_id,
                    status=UnitStatus.ESCALATED,
                    confirmation_status="pending",
                    last_proposal=proposal,
                    last_test_report=report,
                )
                return

        self.state.mark_migrated(run_id, unit_id)
        self.state.update_unit(
            run_id, unit_id,
            status=UnitStatus.MIGRATED,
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
        source_construct = unit.signature or unit.name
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

    def _escalate(self, unit: SymbolRef, run_id: str, reasons: list[str]) -> None:
        unit_id = unit.qualified_name or unit.name
        self.state.mark_escalated(run_id, unit_id)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="escalate",
            result_summary=f"Early escalation: cold + high-risk ({', '.join(reasons)})",
        )

    def _on_exhausted(self, unit: SymbolRef, run_id: str) -> None:
        unit_id = unit.qualified_name or unit.name
        self.state.mark_escalated(run_id, unit_id)
        self.tracer.log_step(
            run_id=run_id,
            unit_id=unit_id,
            step="escalate",
            result_summary=f"Escalated to human after {self.max_retries} retries",
        )
