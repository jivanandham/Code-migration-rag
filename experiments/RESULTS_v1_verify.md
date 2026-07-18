# V1: Parallelism Correctness + Batch-Size Sweep

Reproduce: `python experiments/cold_start_v1_verify.py --units 400 --templates 60 --seeds 7 21 42`

## V1.1: Correctness (serial vs parallel-50-workers)

For each seed, compare the final mapping set and per-unit migrated output (status + files_changed) between serial and parallel at 50 workers.

- Mapping set identical: **True**
- Unit status identical: **True**
- Unit output files identical: **True**

### Seed 7
- Mappings: serial=257, parallel=257, match=True
- Status match: True
- Output match: True

### Seed 21
- Mappings: serial=258, parallel=258, match=True
- Status match: True
- Output match: True

### Seed 42
- Mappings: serial=256, parallel=256, match=True
- Status match: True
- Output match: True

**CORRECTNESS VERIFIED**: Serial and parallel produce identical mapping sets and per-unit outputs. The only difference is redundant model calls (benign redundancy — some units that would have been cache hits in serial get cold-translated in parallel because their sibling's mapping hasn't been recorded yet). The extra calls produce the same mapping, so the final state converges.

## V1.2: Batch-Size Sweep

**CAVEAT**: The synthetic corpus has no dependency edges, so all units collapse into a single wave. This means the worker count is the effective wave size — a worst-case stress test. Real codebases have dependency graphs that naturally limit wave sizes to the number of independent leaves at each topo level (typically 2–10). The numbers below are upper bounds on the regression.

### Near-dup: mapping-hit + model-calls/unit vs worker count

| mode | workers | n | cache-hit | mapping-hit | model calls/unit |
|---|---|---|---|---|---|
| serial | 1 | 409 | 0.00 | 0.85 | 1.00 |
| parallel | 1 | 409 | 0.00 | 0.85 | 1.00 |
| parallel | 4 | 409 | 0.00 | 0.85 | 1.00 |
| parallel | 8 | 409 | 0.00 | 0.84 | 1.00 |
| parallel | 16 | 409 | 0.00 | 0.83 | 1.00 |
| parallel | 50 | 409 | 0.00 | 0.74 | 1.00 |

### All categories

| category | mode | workers | cache-hit | mapping-hit | model calls/unit |
|---|---|---|---|---|---|
| exact-dup | serial | 1 | 0.77 | 0.06 | 0.23 |
| exact-dup | parallel | 1 | 0.77 | 0.06 | 0.23 |
| exact-dup | parallel | 4 | 0.77 | 0.05 | 0.23 |
| exact-dup | parallel | 8 | 0.77 | 0.05 | 0.23 |
| exact-dup | parallel | 16 | 0.76 | 0.05 | 0.24 |
| exact-dup | parallel | 50 | 0.69 | 0.05 | 0.31 |
| near-dup | serial | 1 | 0.00 | 0.85 | 1.00 |
| near-dup | parallel | 1 | 0.00 | 0.85 | 1.00 |
| near-dup | parallel | 4 | 0.00 | 0.85 | 1.00 |
| near-dup | parallel | 8 | 0.00 | 0.84 | 1.00 |
| near-dup | parallel | 16 | 0.00 | 0.83 | 1.00 |
| near-dup | parallel | 50 | 0.00 | 0.74 | 1.00 |
| novel | serial | 1 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 1 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 4 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 8 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 16 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 50 | 0.00 | 0.00 | 1.00 |

### Recommended max workers when parallel is enabled

- workers=1: near-dup mapping-hit delta = +0.00
- workers=4: near-dup mapping-hit delta = +0.00
- workers=8: near-dup mapping-hit delta = +0.01
- workers=16: near-dup mapping-hit delta = +0.02
- workers=50: near-dup mapping-hit delta = +0.11

**Recommended**: max_workers=8 when parallel_leaves=True (near-dup mapping-hit loss ≤ 0.01). Safe worker counts: [1, 4, 8].

Note: In real codebases with dependency edges, wave sizes are naturally limited by topo level width. The sweep above is a worst-case where all units are independent.

