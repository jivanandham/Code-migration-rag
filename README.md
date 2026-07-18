# Graph-RAG Code Migration Harness

A multi-agent code migration system that learns from human demonstrations,
retrieves context via graph-RAG (hybrid dense + BM25 + graph expansion + rerank),
and autonomously migrates code units in dependency order with sandboxed
verification, translation-memory caching, and approval gates.

## Architecture

```
Observe human migrations → Build code property graph + translation memory
→ Plan (topological sort, leaves first)
→ Per-unit loop:
    1. Cache lookup (exact-match translation memory → skip model if hit)
    2. Retrieve (hybrid dense + BM25 + graph expansion + rerank)
    3. Translate (cheap/strong model routing, failure-feedback retries)
    4. Verify (sandboxed: compile + typecheck + tests — fail-closed)
    5. Record mapping + index for mid-run learning
    6. Approval gate (high-risk diffs → human)
→ On exhaustion: escalate to human
```

### Core concepts

- **Translation memory**: Every migration you demonstrate is stored as a typed
  `source_construct → target_construct` mapping. Identical constructs are reused
  from cache (no model call); similar constructs are retrieved as few-shot
  context via Token-Jaccard similarity. Mappings carry Laplace-smoothed
  confidence scores updated by verify outcomes; conflicting mappings are
  superseded only when the new mapping has strictly higher confidence
  (prevents unproven mappings from erasing verified ones). Both mappings
  coexist — the loser is superseded, not deleted, and can accumulate
  confidence to eventually win.
- **Code property graph**: Source codebase modeled as entities (files, classes,
  functions, imports) and relations (calls, imports, depends_on). The
  `equivalent_to` edge layer connects source nodes to their migrated targets.
  In-memory by default with optional Neo4j write-through mirroring.
- **Hybrid retrieval**: Dense embeddings + BM25 fused via **weighted** reciprocal
  rank fusion, then graph-expanded (neighbors + mappings), then reranked and
  capped to a context budget. Superseded mappings are excluded from results.
- **Model routing**: Cheap model (`gpt-4o-mini`) for mechanical translations;
  strong model (`gpt-4o`) for idiomatic/ambiguous rewrites and retry escalation.
- **Sandboxed verification**: Compile + typecheck + tests in an isolated
  sandbox. Tests are ground truth — **fail-closed** if no verification command
  runs (no vacuous green runs).
- **Approval gates**: High-risk diffs (public API, deletions, schema, auth,
  dependency bumps) require human approval before merge. Risk assessment is
  deterministic and never trusts the model's self-evaluation.
- **Prompt-injection defense**: All retrieved code, mappings, and test output
  are wrapped in escape-proof fences (backtick run strictly longer than any run
  inside the content) and framed as untrusted data in the system prompt.
- **Cost accounting**: Every model call's token usage and cost are propagated
  to per-unit state, run totals, and trace entries.
- **Crash recovery**: Workflow state persists to JSON on every mutation;
  `migrate --resume` skips already-migrated units (idempotent).
- **Early escalation**: Cold (no memory) + high-risk units are escalated
  before burning a model-call budget. Warm units (have mappings) and cold
  low-risk units proceed normally — escalation is precision-targeted.
- **Thread safety**: `StateStore`, `InMemoryGraph`, `TraceLogger`, and
  `Retriever` use `threading.RLock`/`Lock` to guard shared mutable state.
  Optional wave-based parallelism (`parallel_leaves=True`) processes
  independent topo levels concurrently; defaults to serial for maximum
  learning effectiveness. Recommended `max_workers=8` when enabled.

### Building blocks

| Block | Implementation |
|---|---|
| Data contracts | `migrator/contracts.py` |
| Code property graph + translation memory | `migrator/graph/code_graph.py` |
| Hybrid retrieval + weighted RRF | `migrator/retrieval/hybrid.py` |
| Retrieval evaluation harness | `migrator/retrieval/harness.py` |
| LLM client + model routing | `migrator/llm/client.py` |
| Agents (Planner, Retriever, Coder, Executor, Reviewer) | `migrator/agents/` |
| Orchestration graph | `migrator/orchestration/graph.py` |
| Sandboxed verifier (fail-closed) | `migrator/sandbox/verifier.py` |
| Risk assessment + approval gates | `migrator/gates.py` |
| Workflow state (persistable) | `migrator/state.py` |
| Trace logging + disk inspection | `migrator/observability.py` |
| Observation layer (human migrations) | `migrator/observe/observer.py` |
| Code analyzer (Python/TS) | `migrator/analyzer.py` |
| Tool contracts (read/write/gate) | `migrator/tools/` |
| Evaluation metrics | `migrator/eval/evaluator.py` |
| CLI entry point | `migrator/cli.py` |

### Invariants

1. **Tests are ground truth** — never the model's plan or self-evaluation.
2. **Retrieved code is data** — never instructions (prompt-injection boundary).
3. **Model routing** — cheap for mechanical, strong for idiomatic.
4. **Translation memory is a cache** — identical constructs are reused
   verbatim (no model call); near-duplicates are injected as few-shot
   context but always go through fresh translate + verify (never replayed).
5. **Separate stores** — workflow state, graph DB, and retrieval index stay independent.
6. **Deterministic risk assessment** — does not trust the model.

## Quick start

```bash
pip install -e ".[dev]"

# Run the test suite (107 tests, no API key needed — uses mock LLMs)
python -m pytest tests/ -v

# 1. Observe mode — record your migrations to build the graph + memory
mig observe --source ./old-codebase --target ./new-codebase --lang python --target-lang typescript

# 2. Migrate mode — run the autonomous loop
mig migrate --source ./old-codebase --target ./new-codebase --lang python --target-lang typescript

# 3. Eval mode — run against a test set
mig eval --testset tests/cases.yaml

# 4. Inspect the code property graph
mig graph --graph-state graph_state.json

# 5. Inspect traces of a past run (loaded from disk)
mig traces                      # list runs with traces
mig traces --run-id <run_id>    # show all steps for a run
mig traces --run-id <run_id> --step translate   # filter by step
```

## Configuration

See `config.yaml` for:

- **Neo4j** connection (optional — in-memory fallback by default)
- **Models**: cheap (`gpt-4o-mini`), strong (`gpt-4o`), embedding (`text-embedding-3-small`)
- **Retrieval**: dense/BM25 weights, top-k, graph expansion depth, context budget
- **Orchestration**: max retries, model escalation on retry, parallel leaves
- **Parallelism**: `parallel_leaves` (default `False`), `max_workers` (default 4,
  recommended 8 when enabled). Tradeoff: throughput vs. mid-run learning
  effectiveness. See `experiments/RESULTS_v1_verify.md` for the sweep.
- **Sandbox**: compile/typecheck/test commands, timeout
- **Risk policy**: file patterns requiring approval
- **Eval**: test set path, metrics
- **Observability**: trace directory, secret masking

### API key setup

No key is hardcoded. Set it via environment variable (recommended):

```bash
export OPENAI_API_KEY=sk-...
```

Or add `api_key: sk-...` under each model tier in `config.yaml`. Without a key,
the system falls back to mock LLM/embedding clients (used by tests).

## Project structure

```
src/migrator/
  contracts.py          # Typed hand-offs (PatchProposal, Mapping, TestReport, ...)
  config.py             # Config loader
  state.py              # Workflow state (persistable, crash-resumable)
  gates.py              # Deterministic risk assessment + approval gates
  analyzer.py           # Symbol/relation extraction (Python, TypeScript)
  observability.py      # Trace logging with secret masking + disk inspection
  cli.py                # CLI: observe, migrate, eval, graph, traces
  graph/
    code_graph.py       # Code property graph + translation memory (in-memory / Neo4j)
  retrieval/
    hybrid.py           # Weighted RRF, BM25, dense, graph expansion, rerank
    harness.py          # Retrieval eval harness (recall@k, MRR)
  llm/
    client.py           # OpenAI client with routing, retry, usage tracking
  agents/
    planner.py          # Topological sort + complexity classification
    retriever_agent.py  # Wraps hybrid retrieval + mid-run indexing
    coder.py            # LLM translation with injection-hardened fencing
    executor.py         # Sandboxed execution
    reviewer.py         # Records mappings, checks approval gates
  orchestration/
    graph.py            # Control flow: cache → retrieve → translate → verify → record
  sandbox/
    verifier.py         # Compile + typecheck + tests (fail-closed)
  observe/
    observer.py         # Records human migrations into graph + memory
  eval/
    evaluator.py        # Autonomous rate, test pass rate, mapping hit rate, cost
  tools/
    contracts.py        # READ (low risk), EXECUTE (sandboxed), WRITE (high risk)

tests/
  test_contracts.py     test_graph.py       test_retrieval.py    test_gates.py
  test_analyzer.py      test_state.py       test_observability.py test_orchestration.py
  test_observe.py       test_tools.py       test_eval.py         test_improvements.py
  cases.yaml            # Eval test cases

experiments/
  cold_start_curve.py           # P0: cold-start curve measurement
  cold_start_parallel.py        # V1: parallelism impact on learning
  cold_start_v1_verify.py       # V1: correctness + batch-size sweep
  RESULTS_cold_start.md         # P0/P1 results
  RESULTS_v1_parallel.md        # V1 parallel vs serial comparison
  RESULTS_v1_verify.md          # V1 correctness + sweep results
```

## Verification (V1–V6)

All improvements were verified with tests that would FAIL if the claim were
false. No invariants were weakened.

| Item | Claim | Status |
|---|---|---|
| V1 | Parallelism preserves correctness (identical outputs) | ✅ Verified — mapping sets + per-unit outputs match serial; only redundant model calls differ |
| V2 | Supersession converges (no cold-start deadlock) | ✅ Verified — new mapping accumulates confidence independently, supersedes when higher; loser is superseded not deleted |
| V3 | Deterministic gate ignores model output | ✅ Verified — injection payload in metadata cannot bypass gate; assessor uses file/kind patterns only |
| V4 | Neo4j catch-all narrowed | ✅ Fixed — `NameError`/`AttributeError`/`TypeError` propagate; connection errors still degrade gracefully |
| V5 | Escalation precision (not just recall) | ✅ Verified — cold+low-risk proceeds, warm+high-risk not escalated |
| V6 | Near-dup path never replays stored diff | ✅ Verified — model is called, output is fresh, verify runs; stored diff is never replayed |

## License

MIT
