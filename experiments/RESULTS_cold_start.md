# Cold-Start Curve (P0)

Reproduce: `python experiments/cold_start_curve.py --units 400 --templates 60 --seeds 7 21 42 --bin 25`

Real orchestration loop (cache, retrieval, mid-run indexing, confidence updates); deterministic mock LLM + always-pass verifier. 400 units/seed, 60 Zipf-weighted templates, mix: 45% exact-dup / 35% near-dup / 20% novel.

## Curve (averaged over seeds, per bin of 25 units)

| units seen | cache-hit rate | mapping-hit rate | model calls/unit |
|---|---|---|---|
| 0–24 | 0.12 | 0.20 | 0.88 |
| 25–49 | 0.25 | 0.36 | 0.75 |
| 50–74 | 0.32 | 0.25 | 0.68 |
| 75–99 | 0.32 | 0.31 | 0.68 |
| 100–124 | 0.32 | 0.32 | 0.68 |
| 125–149 | 0.31 | 0.43 | 0.69 |
| 150–174 | 0.32 | 0.36 | 0.68 |
| 175–199 | 0.37 | 0.39 | 0.63 |
| 200–224 | 0.36 | 0.32 | 0.64 |
| 225–249 | 0.37 | 0.32 | 0.63 |
| 250–274 | 0.48 | 0.21 | 0.52 |
| 275–299 | 0.39 | 0.27 | 0.61 |
| 300–324 | 0.39 | 0.36 | 0.61 |
| 325–349 | 0.48 | 0.29 | 0.52 |
| 350–374 | 0.48 | 0.25 | 0.52 |
| 375–399 | 0.44 | 0.43 | 0.56 |

```
cache-hit   ▁▂▂▂▂▂▂▃▃▃▄▃▃▄▄▃
mapping-hit ▁▃▂▂▂▃▃▃▂▂▁▂▃▂▂▃
```

## Per-category (all seeds pooled)

| category | n | cache-hit | mapping-hit | model calls/unit |
|---|---|---|---|---|
| exact-dup | 551 | 0.77 | 0.06 | 0.23 |
| near-dup | 409 | 0.00 | 0.85 | 1.00 |
| novel | 240 | 0.00 | 0.00 | 1.00 |

## Headline numbers

- Overall cache-hit rate: **0.36**
- Overall mapping-hit rate: **0.32**
- Cache-hit, first bin → last bin: **0.12 → 0.44**
- Mapping-hit, first bin → last bin: **0.20 → 0.43**
- Model calls/unit, first bin → last bin: **0.88 → 0.56**

## Limitations

- Verifier always passes: the curve isolates memory/retrieval dynamics; real verify failures would slow confidence growth, not change the shape.
- BM25-only retrieval (no embeddings): mapping-hit is a lower bound for near-dups whose names differ (single-token identifiers don't match).
- Novel units by construction never hit cache; their mapping-hit rate measures pure retrieval spill-over.
