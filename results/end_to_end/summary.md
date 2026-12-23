| Dataset | Split | System | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 S / R / NEI | Evidence F1 | FEVER |
|---|---|---|---|---|---|---|---|
| scifact | val | majority | 0.410 (0.335-0.484) | 0.194 (0.167-0.218) | 0.58 / 0.00 / 0.00 | - | - |
| scifact | val | claim_only | 0.534 (0.460-0.609) | 0.517 (0.440-0.587) | 0.50 / 0.37 / 0.68 | - | - |
| scifact | val | zeroshot_bm25 | 0.466 (0.385-0.540) | 0.464 (0.384-0.538) | 0.43 / 0.48 / 0.48 | 0.434 | 0.404 |
| scifact | val | zeroshot_rerank | 0.472 (0.391-0.553) | 0.470 (0.387-0.544) | 0.44 / 0.50 / 0.47 | 0.438 | 0.404 |
| scifact | val | zeroshot_oracle | 0.491 (0.416-0.571) | 0.481 (0.400-0.556) | 0.36 / 0.55 / 0.53 | 0.442 | 0.447 |
| scifact | val | finetuned_bm25 | 0.739 (0.671-0.807) | 0.721 (0.648-0.789) | 0.79 / 0.62 / 0.75 | 0.638 | 0.677 |
| scifact | val | finetuned_rerank | 0.739 (0.671-0.807) | 0.722 (0.650-0.790) | 0.80 / 0.64 / 0.73 | 0.638 | 0.671 |
| scifact | val | finetuned_rerank_learned | 0.764 (0.696-0.826) | 0.745 (0.671-0.810) | 0.82 / 0.64 / 0.77 | 0.646 | 0.702 |
| scifact | val | finetuned_oracle | 0.758 (0.689-0.826) | 0.747 (0.673-0.812) | 0.80 / 0.69 / 0.75 | 0.709 | 0.702 |
| scifact | test | majority | 0.413 (0.360-0.470) | 0.195 (0.176-0.213) | 0.58 / 0.00 / 0.00 | - | - |
| scifact | test | claim_only | 0.430 (0.370-0.487) | 0.398 (0.343-0.451) | 0.40 / 0.21 / 0.59 | - | - |
| scifact | test | zeroshot_bm25 | 0.457 (0.400-0.513) | 0.459 (0.402-0.515) | 0.51 / 0.44 / 0.43 | 0.439 | 0.380 |
| scifact | test | zeroshot_rerank | 0.447 (0.390-0.507) | 0.446 (0.388-0.505) | 0.44 / 0.45 / 0.45 | 0.370 | 0.367 |
| scifact | test | zeroshot_oracle | 0.487 (0.427-0.547) | 0.485 (0.422-0.544) | 0.46 / 0.47 / 0.53 | 0.443 | 0.440 |
| scifact | test | finetuned_bm25 | 0.710 (0.660-0.763) | 0.706 (0.651-0.756) | 0.74 / 0.68 / 0.70 | 0.624 | 0.650 |
| scifact | test | finetuned_rerank | 0.717 (0.667-0.767) | 0.713 (0.660-0.765) | 0.75 / 0.69 / 0.69 | 0.642 | 0.653 |
| scifact | test | finetuned_rerank_learned | 0.713 (0.663-0.767) | 0.709 (0.658-0.763) | 0.75 / 0.68 / 0.69 | 0.667 | 0.670 |
| scifact | test | finetuned_oracle | 0.740 (0.690-0.790) | 0.735 (0.684-0.784) | 0.78 / 0.72 / 0.71 | 0.731 | 0.707 |
| climate_fever | val | majority | 0.471 (0.386-0.550) | 0.214 (0.186-0.237) | 0.64 / 0.00 / 0.00 | - | - |
| climate_fever | val | claim_only | 0.500 (0.414-0.586) | 0.448 (0.357-0.533) | 0.63 / 0.33 / 0.38 | - | - |
| climate_fever | val | zeroshot_bm25 | 0.443 (0.357-0.521) | 0.438 (0.354-0.514) | 0.39 / 0.43 / 0.49 | 0.086 | 0.279 |
| climate_fever | val | zeroshot_rerank | 0.457 (0.386-0.536) | 0.456 (0.378-0.535) | 0.41 / 0.48 / 0.48 | 0.142 | 0.293 |
| climate_fever | val | zeroshot_oracle | 0.479 (0.400-0.564) | 0.479 (0.398-0.561) | 0.43 / 0.52 / 0.49 | 0.300 | 0.386 |
| climate_fever | val | finetuned_bm25 | 0.600 (0.521-0.679) | 0.572 (0.478-0.662) | 0.69 / 0.51 / 0.52 | 0.243 | 0.364 |
| climate_fever | val | finetuned_rerank | 0.643 (0.557-0.721) | 0.634 (0.545-0.714) | 0.70 / 0.62 / 0.59 | 0.276 | 0.450 |
| climate_fever | val | finetuned_rerank_learned | 0.657 (0.571-0.729) | 0.654 (0.561-0.730) | 0.71 / 0.69 / 0.57 | 0.291 | 0.450 |
| climate_fever | val | finetuned_oracle | 0.686 (0.607-0.764) | 0.671 (0.580-0.749) | 0.75 / 0.64 / 0.62 | 0.598 | 0.650 |
| climate_fever | test | majority | 0.474 (0.387-0.555) | 0.214 (0.186-0.238) | 0.64 / 0.00 / 0.00 | - | - |
| climate_fever | test | claim_only | 0.599 (0.518-0.679) | 0.551 (0.452-0.639) | 0.69 / 0.43 / 0.53 | - | - |
| climate_fever | test | zeroshot_bm25 | 0.350 (0.277-0.431) | 0.342 (0.261-0.420) | 0.24 / 0.37 / 0.41 | 0.163 | 0.263 |
| climate_fever | test | zeroshot_rerank | 0.365 (0.285-0.438) | 0.364 (0.280-0.440) | 0.36 / 0.36 / 0.37 | 0.163 | 0.234 |
| climate_fever | test | zeroshot_oracle | 0.372 (0.292-0.453) | 0.375 (0.290-0.451) | 0.34 / 0.42 / 0.37 | 0.313 | 0.321 |
| climate_fever | test | finetuned_bm25 | 0.577 (0.489-0.657) | 0.530 (0.437-0.611) | 0.69 / 0.40 / 0.50 | 0.281 | 0.387 |
| climate_fever | test | finetuned_rerank | 0.599 (0.518-0.679) | 0.567 (0.478-0.647) | 0.72 / 0.52 / 0.46 | 0.275 | 0.387 |
| climate_fever | test | finetuned_rerank_learned | 0.569 (0.482-0.650) | 0.534 (0.447-0.612) | 0.70 / 0.49 / 0.41 | 0.288 | 0.372 |
| climate_fever | test | finetuned_oracle | 0.620 (0.540-0.701) | 0.592 (0.503-0.671) | 0.74 / 0.56 / 0.48 | 0.584 | 0.569 |

McNemar tests (exact, two-sided):

| Comparison | A only right | B only right | p-value |
|---|---|---|---|
| scifact_val: finetuned_rerank vs zeroshot_rerank | 60 | 17 | 0.0000 |
| scifact_val: finetuned_rerank vs finetuned_bm25 | 8 | 8 | 1.0000 |
| scifact_val: finetuned_rerank vs finetuned_rerank_learned | 2 | 6 | 0.2891 |
| scifact_val: finetuned_rerank vs claim_only | 58 | 25 | 0.0004 |
| scifact_val: zeroshot_rerank vs zeroshot_bm25 | 10 | 9 | 1.0000 |
| scifact_test: finetuned_rerank vs zeroshot_rerank | 100 | 19 | 0.0000 |
| scifact_test: finetuned_rerank vs finetuned_bm25 | 12 | 10 | 0.8318 |
| scifact_test: finetuned_rerank vs finetuned_rerank_learned | 9 | 8 | 1.0000 |
| scifact_test: finetuned_rerank vs claim_only | 117 | 31 | 0.0000 |
| scifact_test: zeroshot_rerank vs zeroshot_bm25 | 20 | 23 | 0.7608 |
| climate_fever_val: finetuned_rerank vs zeroshot_rerank | 43 | 17 | 0.0011 |
| climate_fever_val: finetuned_rerank vs finetuned_bm25 | 18 | 12 | 0.3616 |
| climate_fever_val: finetuned_rerank vs finetuned_rerank_learned | 5 | 7 | 0.7744 |
| climate_fever_val: finetuned_rerank vs claim_only | 40 | 20 | 0.0135 |
| climate_fever_val: zeroshot_rerank vs zeroshot_bm25 | 13 | 11 | 0.8388 |
| climate_fever_test: finetuned_rerank vs zeroshot_rerank | 39 | 7 | 0.0000 |
| climate_fever_test: finetuned_rerank vs finetuned_bm25 | 18 | 15 | 0.7283 |
| climate_fever_test: finetuned_rerank vs finetuned_rerank_learned | 6 | 2 | 0.2891 |
| climate_fever_test: finetuned_rerank vs claim_only | 24 | 24 | 1.0000 |
| climate_fever_test: zeroshot_rerank vs zeroshot_bm25 | 12 | 10 | 0.8318 |
