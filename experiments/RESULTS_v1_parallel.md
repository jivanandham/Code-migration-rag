# V1: Parallelism Impact on Mid-Run Learning

Reproduce: `python experiments/cold_start_parallel.py --units 400 --templates 60 --seeds 7 21 42 --batch-size 50`

Concurrent workers: **50**. 400 units/seed, 60 templates, seeds: [7, 21, 42].

Metrics from per-unit trace entries (not shared counters), so concurrent units are properly attributed.

## Per-category comparison

| category | mode | n | cache-hit | mapping-hit | model calls/unit |
|---|---|---|---|---|---|
| exact-dup | serial | 551 | 0.77 | 0.06 | 0.23 |
| exact-dup | parallel | 551 | 0.69 | 0.06 | 0.31 |
| near-dup | serial | 409 | 0.00 | 0.85 | 1.00 |
| near-dup | parallel | 409 | 0.00 | 0.74 | 1.00 |
| novel | serial | 240 | 0.00 | 0.00 | 1.00 |
| novel | parallel | 240 | 0.00 | 0.00 | 1.00 |

## Delta (parallel - serial)

| category | cache-hit Δ | mapping-hit Δ | model calls Δ |
|---|---|---|---|
| exact-dup | -0.08 | +0.00 | +0.08 |
| near-dup | +0.00 | -0.11 | +0.00 |
| novel | +0.00 | +0.00 | +0.00 |

## Overall

- Serial:   cache-hit=0.36, mapping-hit=0.32, model calls/unit=0.64
- Parallel: cache-hit=0.32, mapping-hit=0.28, model calls/unit=0.68
- Delta:    cache-hit=-0.04, mapping-hit=-0.04, model calls=+0.04

## Verdict

- **REGRESSION**: cache-hit dropped 0.04 under parallelism.
- **REGRESSION**: mapping-hit dropped 0.04 under parallelism.
- **REGRESSION**: model calls/unit increased 0.04 under parallelism.

Parallelism causes a measurable regression in mid-run learning. It should be a conscious config knob (default OFF), with the tradeoff stated: throughput vs. learning effectiveness.
