# Qwen2.5 retriever comparison

The Qwen2.5-1.5B experiment orchestrator crosses the six LoRA prompt strategies
(controlled zero/one/few-shot and reasoning zero/one/few-shot) with four retrievers.
It also runs one GRPO control without retrieval and four GRPO-RAG variants.

## Retriever variants

| CLI value | Behaviour |
|---|---|
| `context_current` | Current `ContextRetriever`: cosine similarity plus a 0.15 rare-term bonus. |
| `context_legacy` | Historical September implementation: cosine similarity plus a 0.5 rare-term bonus. |
| `fallback_current` | Current local/web fallback: local score threshold 0.60, top-1/top-2 margin 0.03, question filter, and web acceptance threshold 0.45. |
| `fallback_legacy` | Historical September fallback: local threshold 0.60, then up to two raw DuckDuckGo snippets; if web retrieval fails, it keeps the original local result. |

The historical behaviour is reconstructed from the September 2026 implementations
(see commits `8ceaeb8` and `96653d1`). It deliberately reuses the current frozen
index and its recorded embedding-model revision, so the comparison isolates the
retrieval/scoring policy rather than comparing different embedding-model downloads.

## Reproducibility

Retrieval results are cached by retriever, index SHA-256 and ordered question set
under `results/retrieval_cache/`. This is especially important for the two fallback
variants: web results are fetched once per split and then reused across all prompt
strategies. Each experiment writes `retrieval_stats.json` with FIT/TEST source
counts, percentages, retrieval types and mean scores.

The TEST partition is only used for final generation evaluation and retrieval-source
diagnostics. It is never used to train Qwen or select few-shot demonstrations.

## Run

Preview all 29 experiments:

```powershell
uv run python scripts/experiments/run_all_qwen15_experiments.py --dry-run
```

Run the full comparison:

```powershell
uv run python scripts/experiments/run_all_qwen15_experiments.py
```

Run selected comparisons only (names are listed by `--dry-run`):

```powershell
uv run python scripts/experiments/run_all_qwen15_experiments.py --only lora_zero__context_current lora_zero__context_legacy
```

The consolidated results are written to `results/all_qwen15_experiments/summary.json`
and `summary.csv`.
