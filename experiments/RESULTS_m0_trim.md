# M0 — Context-Budget Trim Measurement Report

Reproduce: `python experiments/m0_trim_measurement.py --units 400 --seeds 7 21 42 --budget <N>`

Corpus: 400 units × 3 seeds = 1200 units (45% exact-dup, 35% near-dup, 20% novel).
Code bodies: 200–5000 chars. 2–8 dependency edges per unit. 60 pre-recorded mappings.
Token estimator: `len(text) // 4`.

## Results by budget level

| Budget | Trimmed | % Trimmed | Avg neighbors dropped | Over budget | % Over | Max over | Avg over |
|---|---|---|---|---|---|---|---|
| **12000** (default) | 0 | 0.0% | — | 0 | 0.0% | — | — |
| **4000** | 834 | 69.5% | 4.3 | 1 | 0.1% | +222 | +222 |
| **2000** | 1194 | 99.5% | 7.5 | 556 | **46.3%** | +1006 | +311 |
| **500** | 1200 | 100.0% | 7.8 | 1200 | **100.0%** | +617 | +546 |

## Key findings

1. **At the default budget (12,000)**: Trimming never fires. The synthetic corpus
   code bodies (50–1250 tokens) plus neighbors + mappings stay well under budget.
   No units ship over budget. **0% trim, 0% over-budget.**

2. **At 4,000 tokens**: Trimming fires on 69.5% of units (Phase 1 — neighbor dropping).
   Phase 2/3 (source/mapping truncation) never fire. Only **1 unit** (0.1%) ships
   over budget (+222 tokens). The Phase 2b neighbor-code truncation loop doesn't
   converge perfectly but the issue is rare.

3. **At 2,000 tokens**: Trimming fires on 99.5%. **46.3% of units ship OVER budget**
   (avg +311 tokens, max +1006). Source truncation fires on 29.2% of trimmed units,
   mapping truncation on 5.9%. The 3-phase trim loop fails to converge because:
   - Phase 2b's iterative neighbor-code truncation halves `max_nc_chars` each round
     but only runs 5 rounds, leaving long neighbor bodies at floor
   - Phase 3 (mapping truncation) computes `max_map_chars` as a negative number when
     already over budget, so the `> 100` guard short-circuits and no truncation happens

4. **At 500 tokens**: 100% of units ship over budget. The budget is too small for even
   source + 2 neighbors, and the trim loop converges to ~1000–1100 tokens (2× budget).

5. **M4 check (source alone > budget)**: At default budget (12,000): 0 units. At 500:
   134 units (11.2%, all novel with large bodies). Not relevant at default budget.

## Diagnosis of the trim convergence bug

The root cause is in Phase 2b ([hybrid.py:305–325](file:///src/migrator/retrieval/hybrid.py#L305-L325)):

```python
max_nc_chars = max(100, (budget // max(len(neighbor_code), 1)) * 3)
for idx in range(len(neighbor_code)):
    nc = neighbor_code[idx]
    if len(nc) > max_nc_chars:
        neighbor_code[idx] = nc[:max_nc_chars // 2] + "..." + nc[-max_nc_chars // 4:]
```

- The initial `max_nc_chars` is already too large (e.g., budget=500, 2 neighbors → 750 chars)
- The head+tail truncation keeps 75% of `max_nc_chars` per neighbor (head=50%, tail=25%)
- After 5 rounds with halving, the minimum settles at `max(100, ...)` = 100 chars per neighbor
- With 2 neighbors × 100 chars ÷ 4 = 50 tokens minimum from neighbors alone
- But the source code truncation in Phase 2 uses `budget * 2` chars for head — already
  over-allocating when neighbors exist

Phase 3 mapping truncation has a separate bug: `max_map_chars = (budget - total_tokens + ...) * 4`
produces a negative or very small number when already over budget.

## Recommendation

| Item | Justified? | Reason |
|---|---|---|
| **M1** (under-budget guarantee + neighbor floor) | ✅ **Yes** (correctness) | Even at 4,000 budget, 1 unit leaks. At 2,000, 46% leak. The loop has a structural convergence bug. |
| **M2** (tiktoken) | ❌ **No** | Trimming doesn't fire at default budget. The `//4` estimator is irrelevant when nothing gets trimmed. Only matters if budget is deliberately tight — and then M1's fix is what matters, not counting precision. |
| **M3** (stderr tail truncation) | ✅ **Yes** (correctness) | Independent of trim frequency — it's a Coder correctness bug that causes retries to get useless error context. |
| **M4** (oversized-unit escalation) | ❌ **No** | 0 units have source > budget at the default 12,000. Only relevant at artificially tight budgets. |
