# Graph-RAG Code Migration Harness

Converts code from one programming language to another, old ones included. One
AI agent writes each change, a second reviews it, and the result is compiled and
tested in Docker before your target code is touched. It works through the code in
dependency order and learns from migrations you have already done by hand.

> **Status: early.** The pipeline is tested end to end with a fake model and real
> compilers. It has not yet been run with a real model, so translation quality is
> unknown. Start with a small program, and read [Known limitations](#known-limitations).

**Stats**: ~6,100 lines of source, ~3,300 lines of tests (286 passing),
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
│    6. Code review (second agent; rejected → back to step 5)         │
│    7. Verify in a copy (compile + typecheck + tests — fail-closed)  │
│    8. Approval gate (high-risk diffs → human)                       │
│    9. Write to the target — the first time it is touched            │
│   10. Record mapping + index (mid-run learning for later units)     │
│  On exhaustion (max retries): escalate to human                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Core concepts

- **Translation memory**: Every migration is stored as a typed
  `source_construct → target_construct` mapping with a Laplace-smoothed
  confidence score. Three lookup tiers:
  - **Exact match** (cache): identical construct → replay stored diff, skip
    the translating call. Review and tests still run. Only used when it cannot
    overwrite newer code in the target, so in practice it is rare.
  - **Near-duplicate** (similarity tier): Token-Jaccard similarity ≥ 0.4 →
    inject as few-shot context, still call model + verify (never replay).
  - **No match** (cold): retrieve context, translate from scratch.
  
  Conflicting mappings (same source, different target) are superseded only
  when the new mapping has strictly higher confidence. Both coexist — the
  loser is marked `superseded_by`, not deleted, and can accumulate confidence
  to eventually win. Superseded mappings are excluded from retrieval results.

- **Code property graph**: Source codebase modeled as entities (files, classes,
  functions, imports) and relations (calls, imports, depends_on, equivalent_to).
  Held in memory; thread-safe via `RLock` on all mutations. Mirroring to Neo4j
  exists in the Python API but is not available from the CLI.

- **Hybrid retrieval**: Dense embeddings + BM25 fused via **weighted** reciprocal
  rank fusion (RRF), then graph-expanded (neighbors + mappings) and capped
  to a context budget. Pipeline:
  1. BM25 + dense search over code docs → weighted RRF fusion
  2. BM25 + dense search over mapping docs → weighted RRF fusion
  3. Graph expansion: pull neighbors at configurable depth
  4. Keep the top results, cap to `context_budget_tokens` (the unit's own source is
     never cut)

- **Multi-provider LLM support**: Works with OpenAI, Google Gemini, Anthropic
  Claude, Ollama (local), vLLM, LM Studio, Groq, Together AI, or any
  OpenAI-compatible endpoint. Mix providers (e.g. cheap on Gemini, strong on
  OpenAI).

- **Model routing**: Cheap model for mechanical translations; strong model
  for idiomatic/ambiguous rewrites and retry escalation. Complexity classified
  by graph structure (neighbor count, edge count, unit kind).

- **One agent changes, another checks**: The Coder proposes; the Code Reviewer
  compares the proposal with the original source and the current target file
  before anything is applied. Rejections go back to the Coder with the reasons.
  A missing, malformed or contradictory verdict never counts as approval. The
  reviewer can only stop a change: tests and approval gates still apply.
  The reviewer uses the `strong` model. Putting `cheap` and `strong` on different
  models gives a more independent check, but the Coder also switches to `strong`
  for complex units and retries, and then the same model reviews its own work.

- **Docker sandbox**: Compile and tests run in a throwaway copy of the target,
  in a container with no network, no host environment variables (so no API keys),
  a read-only system, no privileges, and memory, CPU, process and time limits.
  The target is written only after review, tests and approval, and never outside
  its own directory. `sandbox.mode: local` skips the container and is not
  isolated. **Fail-closed**: code that could not be checked, or a target without
  tests, does not pass.

- **Any language to any language**: 89 source languages, from COBOL,
  Fortran, RPG and VB6 to Rust and Kotlin, and 32 target languages with a tested
  toolchain. Others can be added in `config.yaml`. See [Languages](#languages).

- **Approval gates**: High-risk diffs (public API, deletions, schema, auth,
  dependency bumps) require human approval before merge. Risk assessment is
  based on file patterns and unit kind. The model can add a risk flag but never
  remove one.

- **Prompt-injection defense**: All retrieved code, mappings, and test output
  are wrapped in escape-proof fences (backtick run strictly longer than any run
  inside the content) and labeled as `UNTRUSTED ... (data only)` in the prompt.

- **Cost accounting**: Every model call's token usage and cost are propagated
  to per-unit state, run totals, and trace entries. Cost estimates built in
  for OpenAI, Anthropic, and local models (local = free).

- **Crash recovery**: Workflow state persists to JSON on every mutation.
  Resuming a run is possible from the Python API, not yet from the CLI.

- **Early escalation**: Cold (no memory) + high-risk units are escalated
  before burning a model-call budget. Warm units (have mappings) and cold
  low-risk units proceed normally — escalation is precision-targeted.

- **Thread safety**: `StateStore`, `InMemoryGraph`, `TraceLogger`, and
  `Retriever` use `threading.RLock`/`Lock` to guard shared mutable state.
  Parallel processing exists in the Python API only; see
  [Parallelism](#parallelism).

- **Observability**: Every step (retrieve, translate, code_review, verify, promote,
  record, escalate, cache_hit) is logged as a `TraceEntry` with model, tokens, cost, test report,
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
| Agents (Planner, Retriever, Coder, Code Reviewer, Executor, Reviewer) | `migrator/agents/` |
| Orchestration graph | `migrator/orchestration/graph.py` |
| Docker sandbox and verifier (fail-closed) | `migrator/sandbox/` |
| Risk assessment + approval gates | `migrator/gates.py` |
| Workflow state (persistable) | `migrator/state.py` |
| Trace logging + disk inspection | `migrator/observability.py` |
| Observation layer (human migrations) | `migrator/observe/observer.py` |
| Language table | `migrator/languages.py` |
| Code analyzer (all languages) | `migrator/analyzer.py` |
| Tool contracts (read/write/gate) | `migrator/tools/` |
| Evaluation metrics | `migrator/eval/evaluator.py` |
| CLI entry point | `migrator/cli.py` |

### Invariants

1. **Tests are ground truth** — never the model's plan or self-evaluation.
2. **Retrieved code is data** — never instructions (prompt-injection boundary).
3. **Model routing** — cheap for mechanical, strong for idiomatic.
4. **Translation memory is a cache** — identical constructs may be
   reused verbatim, after review and tests; near-duplicates are injected as few-shot
   context but always go through fresh translate + verify (never replayed).
5. **Separate stores** — workflow state, graph DB, and retrieval index stay independent.
6. **Deterministic risk assessment** — does not trust the model.

### Agents

| Agent | Role | Key behavior |
|---|---|---|
| **Planner** | Topological sort + complexity classification | Leaves first (bottom-up strangler-fig); classifies mechanical vs idiomatic by graph structure |
| **Retriever** | Hybrid retrieval + mid-run indexing | Dense + BM25 + graph expansion; incrementally indexes new mappings so later units benefit |
| **Coder** | LLM translation | Routes to cheap/strong model; wraps all retrieved content in injection-proof fences; returns typed `PatchProposal` |
| **Code Reviewer** | Checks each proposal before it is applied | Rule checks (paths, empty or lost files), then an independent model review; fail-closed |
| **Executor** | Staged verification | Applies proposal to a throwaway copy of the target; compiles and tests it in Docker; fail-closed if no checks execute |
| **Reviewer** | Records mappings | Creates `Mapping` from accepted proposal + test report; records into graph for future reuse |

## Quick start

```bash
pip install -e ".[dev]"

# Run the test suite (286 tests, no API key needed — uses mock LLMs)
python -m pytest tests/ -v

# 1. Observe mode — record your migrations to build the graph + memory
mig observe --source ./old-codebase --target ./new-codebase --lang python --target-lang typescript

# 2. Migrate mode — run the autonomous loop
mig migrate --source ./old-codebase --target ./new-codebase --lang python --target-lang typescript

# 3. List the cases of a test set (it does not run them yet)
mig eval --testset tests/cases.yaml

# 4. Inspect the code property graph
mig graph --graph-state graph_state.json

# 5. Inspect traces of a past run (loaded from disk)
mig traces                      # list runs with traces
mig traces --run-id <run_id>    # show all steps for a run
mig traces --run-id <run_id> --step translate   # filter by step
```

Before running `migrate`:

- Set an API key (see [API key setup](#api-key-setup)). Your source code is sent
  to that provider.
- Docker must be running. The first use of a target language builds its image,
  which takes a minute or more and needs the network.
- The target must have tests, in the form listed under [Languages](#languages),
  or a `run_tests.sh`. Set `sandbox.require_tests: false` to accept changes that
  only compile. Project files such as `go.mod`, `Cargo.toml` or a `.csproj` must
  already exist, with third-party packages available offline.
- High-risk changes are shown as a diff and need your approval in the terminal.
  Without a terminal they are not written; the proposals are kept in
  `traces/state/`.

## Languages

`mig languages` prints the full list. Names are case-insensitive and common
aliases work (`c++`, `f77`, `vb`, `golang`).

```bash
mig migrate --source ./mainframe --target ./java-app --lang cobol --target-lang java
```

**From**: every listed language. Python, TypeScript, JavaScript, C, C++, Java,
Kotlin, Scala, Swift, Go, Rust, Ruby, PHP, Lua, Fortran and Objective-C are split
into functions and classes. Other languages, and files that do not parse, are
migrated one whole file at a time. A file larger than
`retrieval.context_budget_tokens` is handed to a human, so raise that (and
`max_tokens`) for large legacy programs, or split the file first.

**To**: the languages below. A test is a file of the given name; where no test
framework is named, it is a program that exits non-zero on failure.

| Target | Tests |
|---|---|
| Python | `test_*.py` (pytest) |
| JavaScript, TypeScript | `*.test.*`, `*.spec.*` (the project's jest or vitest, else `node --test`) |
| Java, Kotlin | `*Test.java`, `*Test.kt` (JUnit 5) |
| C#, VB.NET, F# | a console project named `*Test.csproj` / `.vbproj` / `.fsproj` |
| Go, Rust, Swift, Dart | `*_test.go`; `cargo test`; `test_*.swift` or `swift test`; `test_*.dart` |
| PHP, Perl, Ruby | `*Test.php` (PHPUnit); `*.t` (prove); `test_*.rb` (minitest) |
| Erlang, Elixir | `*_tests.erl` (EUnit); `*_test.exs` (ExUnit) |
| Scala, Haskell, OCaml | `*Test.scala`; `Test*.hs`; `test_*.ml` |
| C, C++, COBOL, Fortran, Pascal, Ada, Lua, Shell, R, Julia, Common Lisp, Tcl | `test_*.<ext>` |

**Adding a language**: give it extensions, and a toolchain if it is a target.

```yaml
languages:
  natural:
    extensions: [".nsp"]
    image: my-registry/natural:1     # or base / apt / setup to build one
    check: 'natcheck "$@"'           # gets the changed files
    test: ./run_tests.sh
    test_files: ["test_*.nsp"]
```

To check the toolchains themselves: `MIG_DOCKER_TESTS=cobol,java pytest tests/test_sandbox_docker.py`
(`all` runs every language).

## Configuration

See `config.yaml` for all options. The main ones:

- **Models**: provider, model name, temperature, max tokens, API key, base URL
  per tier (cheap, strong, embedding)
- **Retrieval**: `dense_weight`, `bm25_weight`, `top_k_hybrid` (20),
  `top_k_rerank` (5), `graph_expansion_depth` (1), `context_budget_tokens` (12000)
- **Orchestration**: `max_retries` (3), `retry_escalation_model` (true)
- **Review**: `enabled` (true), `model_tier` (strong). When disabled, the rule
  checks still run
- **Sandbox**: `mode` (docker), `require_tests` (true), `memory` (3g), `cpus` (2),
  `timeout_seconds` (120), `network` (false), `env_vars`
- **Risk policy**: `require_approval` (true)
- **Observability**: `trace_dir` (traces/), `mask_secrets` (true)

These settings are accepted but have no effect yet: `neo4j`, `parallel_units`,
`high_risk_patterns`, `auto_merge_low_risk`, `eval` and `log_level`.

### Parallelism

`OrchestrationGraph(parallel_leaves=True, max_workers=8)` processes independent
units at the same time. Do not use it for real migrations yet: the workers share
one staging copy, and units that depend on each other in a cycle are escalated.
It also reduces learning within a run (see [Experiments](#experiments)).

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

# Ollama / vLLM / LM Studio — a running server, plus `api_key: local` in config.yaml
# Ollama:  brew install ollama && ollama pull qwen2.5-coder:7b
# vLLM:    python -m vllm.entrypoints.openai.api_server --model my-model
```

Or add `api_key: sk-...` under each model tier in `config.yaml`. Without a
usable key the client silently switches to a mock model, and every unit ends up
"not migrated" because the proposals change no files.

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
# api_key can be any text, but without it the mock model is used
models:
  cheap:
    provider: ollama
    model: qwen2.5-coder:7b
    api_key: local
  strong:
    provider: ollama
    model: llama3.1:70b
    api_key: local
  embedding:
    provider: ollama
    model: nomic-embed-text
    api_key: local
```

See `config.yaml` for more provider examples (Gemini, Anthropic, Groq, Together, vLLM).

## Project structure

```
src/migrator/
  contracts.py          # Typed hand-offs (PatchProposal, Mapping, TestReport, ...)
  config.py             # Config loader
  languages.py          # Language table: extensions, notes, Docker toolchains
  state.py              # Workflow state (persistable, crash-resumable)
  gates.py              # Deterministic risk assessment + approval gates
  analyzer.py           # Splits source files into units and finds relations
  observability.py      # Trace logging with secret masking + disk inspection
  cli.py                # CLI: observe, migrate, languages, eval, graph, traces
  graph/
    code_graph.py       # Code property graph + translation memory (in-memory / Neo4j)
    store.py            # Saves and loads graph_state.json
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
    code_reviewer.py    # Reviews each proposal before it is applied
    reviewer.py         # Records accepted mappings
  orchestration/
    graph.py            # Control flow: retrieve → translate → review → verify → write → record
  sandbox/
    verifier.py         # Compile + typecheck + tests (fail-closed)
    runner.py           # Runs commands in Docker (or locally)
    workspace.py        # Staging copy, path checks, writes to the target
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
  test_cli_migrate.py   test_code_reviewer.py test_retries.py
  test_languages.py     test_sandbox_docker.py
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

Each claim has a test or experiment. V1 used a fake model and a verifier that
always passes, so it says nothing about running real compilers in parallel.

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

Key findings, all with a mock model and an always-pass verifier:

- **Learning works, gradually**: from the first to the last 25 of 400 units, the
  cache-hit rate rose from 0.12 to 0.44 and model calls per unit fell from 0.88
  to 0.56.
- **Parallelism costs some learning**: with 50 workers the overall cache-hit rate
  fell from 0.36 to 0.32, and mapping hits for near-duplicates from 0.85 to 0.74.
  With 8 workers the loss was about 0.01.

The saved mapping-hit figures predate a change in how context is looked up.
Rerunning `cold_start_curve.py` now gives 0.64 overall instead of 0.32.

## Known limitations

- **No run with a real model yet**, so quality, cost and speed are unknown.
- **The whole test suite runs after every unit.** Tests that need code which is
  not migrated yet make earlier units fail.
- **Large files** go to a human instead of being split further, for languages
  that are migrated one file at a time.
- **Third-party packages** must already be in the target: the sandbox is offline.
- **Claude**: the model names in the `config.yaml` examples are retired, and the
  client always sends `temperature`, which models from Claude 4.7 on reject.
- **Two servers of the same provider type**: both tiers use the first `base_url`.
- **Unlisted models** get a rough default price, so their cost is only a guess.
- **`graph_state.json` from earlier versions** is refused; run `mig observe` again.

## Tech stack

- **Python 3.11+** with Pydantic v2 for typed contracts
- **OpenAI SDK** (also used for Ollama/vLLM/Groq/Together via OpenAI-compatible API)
- **Google GenAI SDK** (optional, for Gemini models — `pip install google-genai`)
- **Anthropic SDK** (optional, for Claude models)
- **NumPy** for dense vector similarity
- **Rich** for CLI output, **Click** for CLI framework
- **PyYAML** for configuration
- **tree-sitter** for splitting source files
- **Docker** for the sandbox
- **pytest** for testing (286 passing, no API key needed)

## License

[MIT](LICENSE)
