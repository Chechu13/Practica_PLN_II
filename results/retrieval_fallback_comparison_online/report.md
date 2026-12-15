# Retrieval quality evaluation

- Test examples: 70
- Questions with annotated gold context: 51
- Device: cuda
- Web enabled: True
- Seed / test size: 42 / 0.2

## Local ranking against the annotated context

| Version | K | N | Hit rate | Precision@K | Recall@K | MRR | nDCG@K | Answer-string hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 1 | 51 | 0.784 | 0.784 | 0.784 | 0.835 | 0.784 | 0.667 |
| v1 | 3 | 51 | 0.882 | 0.294 | 0.882 | 0.835 | 0.833 | 0.750 |
| v1 | 5 | 51 | 0.941 | 0.188 | 0.941 | 0.835 | 0.859 | 0.800 |
| v1 | 10 | 51 | 0.961 | 0.096 | 0.961 | 0.835 | 0.866 | 0.817 |
| v2 | 1 | 51 | 0.882 | 0.882 | 0.882 | 0.908 | 0.882 | 0.750 |
| v2 | 3 | 51 | 0.941 | 0.314 | 0.941 | 0.908 | 0.917 | 0.800 |
| v2 | 5 | 51 | 0.941 | 0.188 | 0.941 | 0.908 | 0.917 | 0.800 |
| v2 | 10 | 51 | 0.941 | 0.094 | 0.941 | 0.908 | 0.917 | 0.800 |
| v3 | 1 | 51 | 0.882 | 0.882 | 0.882 | 0.908 | 0.882 | 0.750 |
| v3 | 3 | 51 | 0.941 | 0.314 | 0.941 | 0.908 | 0.917 | 0.800 |
| v3 | 5 | 51 | 0.941 | 0.188 | 0.941 | 0.908 | 0.917 | 0.800 |
| v3 | 10 | 51 | 0.941 | 0.094 | 0.941 | 0.908 | 0.917 | 0.800 |

## End-to-end fallback

| Version | Coverage | Answerable accept | Unanswerable abstention | False accept | Gold-context match | Answer-string match | Local rate | Web rate | Mean fallback (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.700 | 0.767 | 0.700 | 0.300 | 0.529 | 0.717 | 0.471 | 0.229 | 2.9716 |
| v2 | 0.700 | 0.783 | 0.800 | 0.200 | 0.588 | 0.830 | 0.471 | 0.229 | 3.0270 |
| v3 | 0.914 | 1.000 | 0.600 | 0.400 | 0.765 | 0.850 | 0.629 | 0.286 | 2.2265 |

## Interpretation notes

- Gold-context ranking uses one annotated relevant context per question. Hit rate and recall@K are therefore identical; precision@K is 1/K when that single gold context appears in the first K results.
- Answer-string hit rate checks whether the normalized reference answer appears literally in a retrieved context. It is a conservative diagnostic, not a semantic relevance or factuality judgement; aliases and paraphrases may be missed.
- Gold-context match rate checks exact context-ID equality for the final fallback result. A different context may still contain valid evidence.
- Accepted precision proxy is based on the dataset's answerable label, not on whether the selected context actually supports the answer.
- Web results do not have annotated gold context IDs in this dataset. Their quality must be reviewed separately; a successful web lookup is not proof of factual correctness.
- v3 shares v2's local ContextRetriever implementation, so their local ranking metrics should match. Differences in end-to-end metrics come from fallback routing/acceptance policy.
