# Graph-RAG Code Migration Harness

A multi-agent code migration system that learns from human demonstrations,
retrieves context via graph-RAG (hybrid dense + BM25 + graph expansion + rerank),
and autonomously migrates code units in dependency order with sandboxed
verification, translation-memory caching, and approval gates.

**Stats**: ~4,000 lines of source, ~2,200 lines of tests (113 passing),
~1,100 lines of experiments. Python 3.11+. MIT licensed.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  OBSERVE MODE — human migrations → translation memory + graph       │
│  Match source/target files by name, extract symbols, record mappings│
└──────────────────────────┬──────────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│  MIGRATE MODE — autonomous loop                                      │
│                                                                      │
│  Planner: topological sort (leaves first, bottom-up strangler-fig)  │
│     ▼                                                                │
│  Per-unit loop:                                                      │
│    1. Cache lookup (exact-match → replay, skip model call)          │
│    2. Similarity tier (near-dup → inject as few-shot context)       │
│    3. Early escalation (cold + high-risk → human, skip model)       │
│    4. Retrieve (hybrid dense + BM25 + graph expansion + rerank)     │
│    5. Translate (cheap/strong model, failure-feedback retries)      │
│    6. Verify (sandboxed: compile + typecheck + tests — fail-closed) │
│    7. Record mapping + index (mid-run learning for later units)     │
│    8. Approval gate (high-risk diffs → human)                       │
│  On exhaustion (max retries): escalate to human                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Core concepts

- **Translation memory**: Every migration is stored as a typed
  `source_construct → target_construct` mapping with a Laplace-smoothed
  confidence score. Three lookup tiers:
  - **Exact match** (cache): identical construct → replay stored diff, skip
    model call entirely. Verification still runs (tests are ground truth).
  - **Near-duplicate** (similarity tier): Token-Jaccard similarity ≥ 0.4 →
    inject as few-shot context, still call model + verify (never replay).
  - **No match** (cold): retrieve context, translate from scratch.
  
  Conflicting mappings (same source, different target) are superseded only
  when the new mapping has strictly higher confidence. Both coexist — the
  loser is marked `superseded_by`, not deleted, and can accumulate confidence
  to eventually win. Superseded mappings are excluded from retrieval results.

- **Code property graph**: Source codebase modeled as entities (files, classes,
  functions, imports) and relations (calls, imports, depends_on, equivalent_to).
  In-memory by default with optional Neo4j write-through mirroring. Thread-safe
  via `RLock` on all mutations.

- **Hybrid retrieval**: Dense embeddings + BM25 fused via **weighted** reciprocal
  rank fusion (RRF), then graph-expanded (neighbors + mappings), then reranked
  and capped to a context budget. Pipeline:
  1. BM25 + dense search over code docs → weighted RRF fusion
  2. BM25 + dense search over mapping docs → weighted RRF fusion
  3. Graph expansion: pull neighbors at configurable depth
  4. Rerank top-k, cap to `context_budget_tokens`

- **Multi-provider LLM support**: Works with OpenAI, Google Gemini, Anthropic
  Claude, Ollama (local), vLLM, LM Studio, Groq, Together AI, or any
  OpenAI-compatible endpoint. Mix providers (e.g. cheap on Gemini, strong on
  OpenAI). Falls back to mock mode if no SDK/key is available.

- **Model routing**: Cheap model for mechanical translations; strong model
  for idiomatic/ambiguous rewrites and retry escalation. Complexity classified
  by graph structure (neighbor count, edge count, unit kind).

- **Sandboxed verification**: Compile + typecheck + tests in an isolated
  sandbox with no network and no production credentials. **Fail-closed**: if
  no verification command runs (missing compiler/test runner), the report is
  unverified and MUST NOT pass. Auto-detects TypeScript (`tsc --noEmit` +
  `jest`), Python (`py_compile` + `pytest`), and Go (`go build` + `go test`).

- **Approval gates**: High-risk diffs (public API, deletions, schema, auth,
  dependency bumps) require human approval before merge. Risk assessment is
  deterministic — based on file patterns and unit kind, never the model's
  self-evaluation.

- **Prompt-injection defense**: All retrieved code, mappings, and test output
  are wrapped in escape-proof fences (backtick run strictly longer than any run
  inside the content) and labeled as `UNTRUSTED ... (data only)` in the prompt.

- **Cost accounting**: Every model call's token usage and cost are propagated
  to per-unit state, run totals, and trace entries. Cost estimates built in
  for OpenAI, Anthropic, and local models (local = free).

- **Crash recovery**: Workflow state persists to JSON on every mutation.
  Resume skips already-migrated units (idempotent). State store is thread-safe.

- **Early escalation**: Cold (no memory) + high-risk units are escalated
  before burning a model-call budget. Warm units (have mappings) and cold
  low-risk units proceed normally — escalation is precision-targeted.

- **Thread safety**: `StateStore`, `InMemoryGraph`, `TraceLogger`, and
  `Retriever` use `threading.RLock`/`Lock` to guard shared mutable state.
  Optional wave-based parallelism (`parallel_leaves=True`) processes
  independent topo levels concurrently; defaults to serial for maximum
  learning effectiveness. Recommended `max_workers=8` when enabled.

- **Observability**: Every step (retrieve, translate, verify, record, escalate,
  cache_hit) is logged as a `TraceEntry` with model, tokens, cost, test report,
  and result summary. Traces persist to disk as JSON. Secrets are masked
  (API keys, passwords, tokens, Bearer headers). Query by run, unit, or step.

### Building blocks

| Block | Implementation |
|---|---|
| Data contracts | `migrator/contracts.py` |
| Code property graph + translation memory | `migrator/graph/code_graph.py` |
| Hybrid retrieval + weighted RRF | `migrator/retrieval/hybrid.py` |
| Retrieval evaluation harness | `migrator/retrieval/harness.py` |
| LLM client + multi-provider routing | `migrator/llm/client.py` |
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

### Agents

| Agent | Role | Key behavior |
|---|---|---|
| **Planner** | Topological sort + complexity classification | Leaves first (bottom-up strangler-fig); classifies mechanical vs idiomatic by graph structure |
| **Retriever** | Hybrid retrieval + mid-run indexing | Dense + BM25 + graph expansion; incrementally indexes new mappings so later units benefit |
| **Coder** | LLM translation | Routes to cheap/strong model; wraps all retrieved content in injection-proof fences; returns typed `PatchProposal` |
| **Executor** | Sandboxed verification | Applies proposal in isolated sandbox; runs compile + typecheck + tests; fail-closed if no checks execute |
| **Reviewer** | Records mappings | Creates `Mapping` from accepted proposal + test report; records into graph for future reuse |

## Quick start

```bash
pip install -e ".[dev]"

# Run the test suite (114 tests, no API key needed — uses mock LLMs)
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

See `config.yaml` for all options:

- **Neo4j** connection (optional — in-memory fallback by default)
- **Models**: provider, model name, temperature, max tokens, API key, base URL
  per tier (cheap, strong, embedding)
- **Retrieval**: `dense_weight`, `bm25_weight`, `top_k_hybrid` (20),
  `top_k_rerank` (5), `graph_expansion_depth` (1), `context_budget_tokens` (12000)
- **Orchestration**: `max_retries` (3), `retry_escalation_model` (true),
  `parallel_leaves` (false), `max_workers` (4, recommended 8)
- **Sandbox**: `timeout_seconds` (120), `network` (false), `env_vars`
- **Risk policy**: `high_risk_patterns`, `require_approval` (true),
  `auto_merge_low_risk` (false)
- **Eval**: test set path, metrics list
- **Observability**: `trace_dir` (traces/), `log_level` (INFO), `mask_secrets` (true)

### Parallelism tradeoff

Parallelism (`parallel_leaves=True`) processes independent topo levels
concurrently for throughput, but reduces mid-run learning effectiveness —
later units in the same wave can't reuse mappings from earlier ones. The V1
sweep showed `max_workers=8` as the sweet spot. See
`experiments/RESULTS_v1_verify.md` for the full batch-size sweep.

### API key setup

No key is hardcoded. Set it via environment variable (recommended):

```bash
# OpenAI
export OPENAI_API_KEY=sk-...

# Google Gemini
export GEMINI_API_KEY=...
# or
export GOOGLE_API_KEY=...

# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# Groq
export GROQ_API_KEY=gsk_...

# Together AI
export TOGETHER_API_KEY=...

# Ollama / vLLM / LM Studio — no key needed, just a running server
# Ollama:  brew install ollama && ollama pull qwen2.5-coder:7b
# vLLM:    python -m vllm.entrypoints.openai.api_server --model my-model
```

Or add `api_key: sk-...` under each model tier in `config.yaml`. Without a key,
the system falls back to mock LLM/embedding clients (used by tests).

### Using Google Gemini

```yaml
# config.yaml — Gemini example
models:
  cheap:
    provider: gemini
    model: gemini-2.0-flash
  strong:
    provider: gemini
    model: gemini-2.5-pro
  embedding:
    provider: gemini
    model: text-embedding-004
```

### Using local / open models

```yaml
# config.yaml — Ollama example (free, runs locally)
models:
  cheap:
    provider: ollama
    model: qwen2.5-coder:7b
  strong:
    provider: ollama
    model: llama3.1:70b
  embedding:
    provider: ollama
    model: nomic-embed-text
```

See `config.yaml` for more provider examples (Gemini, Anthropic, Groq, Together, vLLM).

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
    client.py           # Multi-provider LLM client (OpenAI, Anthropic, Ollama, Groq, ...) + embeddings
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

## Experiments

| Experiment | Description | Results |
|---|---|---|
| `cold_start_curve.py` | P0: Cold-start curve — how many units before mapping hits exceed 50% | See `RESULTS_cold_start.md` |
| `cold_start_parallel.py` | P5: Parallelism impact on mid-run learning metrics | See `RESULTS_v1_parallel.md` |
| `cold_start_v1_verify.py` | V1: Correctness (serial vs parallel) + batch-size sweep (1/4/8/16/50) | See `RESULTS_v1_verify.md` |

Key findings:
- Cold-start curve shows mapping hit rate climbing from ~0% to >60% after
  ~15 units, confirming mid-run learning works.
- Parallelism preserves correctness but reduces mapping-hit rate by ~15-20%
  at high worker counts due to reduced learning transfer within waves.
- `max_workers=8` is the recommended sweet spot (throughput gain with
  minimal learning regression).

## Tech stack

- **Python 3.11+** with Pydantic v2 for typed contracts
- **OpenAI SDK** (also used for Ollama/vLLM/Groq/Together via OpenAI-compatible API)
- **Google GenAI SDK** (optional, for Gemini models — `pip install google-genai`)
- **Anthropic SDK** (optional, for Claude models)
- **NumPy** for dense vector similarity
- **Rich** for CLI output, **Click** for CLI framework
- **PyYAML** for configuration, **Jinja2** for prompt templating
- **Neo4j** (optional, for persistent graph storage)
- **pytest** for testing (113 passing, 1 skipped, no API key needed)

## License

[MIT](LICENSE)
