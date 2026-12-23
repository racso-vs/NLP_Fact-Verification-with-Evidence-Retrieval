Dense model: `sentence-transformers/all-MiniLM-L6-v2`, re-ranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 50 of `hybrid_rrf`.

| Dataset | Split | System | MRR (95% CI) | R@1 | R@5 | R@10 | R@50 | Hit@10 |
|---|---|---|---|---|---|---|---|---|
| scifact | val | bm25 | 0.801 (0.728-0.867) | 0.731 | 0.879 | 0.916 | 0.960 | 0.921 |
| scifact | val | dense | 0.800 (0.738-0.861) | 0.686 | 0.884 | 0.931 | 0.970 | 0.931 |
| scifact | val | hybrid_wsum | 0.827 (0.760-0.883) | 0.731 | 0.923 | 0.965 | 0.990 | 0.970 |
| scifact | val | hybrid_rrf | 0.828 (0.757-0.888) | 0.761 | 0.879 | 0.931 | 0.990 | 0.931 |
| scifact | val | rerank | 0.862 (0.811-0.911) | 0.757 | 0.960 | 0.975 | 0.990 | 0.980 |
| scifact | test | bm25 | 0.789 (0.740-0.840) | 0.696 | 0.862 | 0.912 | 0.951 | 0.925 |
| scifact | test | dense | 0.735 (0.682-0.786) | 0.613 | 0.869 | 0.912 | 0.979 | 0.920 |
| scifact | test | hybrid_wsum | 0.838 (0.794-0.882) | 0.740 | 0.906 | 0.960 | 0.993 | 0.968 |
| scifact | test | hybrid_rrf | 0.819 (0.773-0.865) | 0.724 | 0.901 | 0.950 | 0.988 | 0.963 |
| scifact | test | rerank | 0.854 (0.811-0.894) | 0.765 | 0.928 | 0.961 | 0.988 | 0.968 |
| climate_fever | val | bm25 | 0.379 (0.303-0.465) | 0.128 | 0.325 | 0.416 | 0.627 | 0.554 |
| climate_fever | val | dense | 0.416 (0.336-0.500) | 0.143 | 0.341 | 0.425 | 0.667 | 0.630 |
| climate_fever | val | hybrid_wsum | 0.435 (0.356-0.520) | 0.143 | 0.374 | 0.491 | 0.767 | 0.696 |
| climate_fever | val | hybrid_rrf | 0.421 (0.347-0.507) | 0.147 | 0.358 | 0.489 | 0.758 | 0.696 |
| climate_fever | val | rerank | 0.478 (0.400-0.562) | 0.173 | 0.452 | 0.586 | 0.758 | 0.761 |
| climate_fever | test | bm25 | 0.391 (0.313-0.477) | 0.132 | 0.381 | 0.463 | 0.615 | 0.633 |
| climate_fever | test | dense | 0.399 (0.322-0.478) | 0.102 | 0.354 | 0.508 | 0.712 | 0.689 |
| climate_fever | test | hybrid_wsum | 0.497 (0.419-0.580) | 0.156 | 0.450 | 0.578 | 0.761 | 0.744 |
| climate_fever | test | hybrid_rrf | 0.465 (0.388-0.553) | 0.127 | 0.450 | 0.542 | 0.758 | 0.689 |
| climate_fever | test | rerank | 0.455 (0.377-0.541) | 0.163 | 0.465 | 0.600 | 0.758 | 0.756 |
