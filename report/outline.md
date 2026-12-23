# Report outline (5-10 pages)

Notes and questions only: write the text yourselves.

## Abstract (150 words)
- Task, datasets, pipeline, main numbers, main limitation.

## 1. Introduction
- Why verify claims against evidence? What makes scientific and climate claims hard?
- Your contributions, in three points.

## 2. Related work (10+ papers)
Check and read each one before citing it.
- Datasets: Thorne et al. 2018 (FEVER); Wadden et al. 2020 (SciFact); Diggelmann et al. 2020 (Climate-FEVER).
- Retrieval: Robertson and Zaragoza 2009 (BM25); Reimers and Gurevych 2019 (Sentence-BERT);
  Karpukhin et al. 2020 (DPR); Cormack et al. 2009 (reciprocal rank fusion);
  Nogueira and Cho 2019 (BERT re-ranking).
- Verification: He et al. (DeBERTa, DeBERTaV3); Williams et al. 2018 (MultiNLI);
  Hu et al. 2022 (LoRA); Wadden et al. 2022 (MultiVerS).
- Limits: Schuster et al. 2019 (claim-only bias in FEVER); Guo et al. 2017 (calibration).

## 3. Data and methodology
- Sizes and splits (README, notebook); duplicates removed; DISPUTED claims set aside.
- Each Climate-FEVER document is one sentence: what does this change?
- Pipeline figure: BM25 + dense, fusion, cross-encoder, sentence-level NLI, aggregation.
- Fine-tuning setup: configs/verifier.yaml; negatives for NOT_ENOUGH_INFO; seed 42.

## 4. Experiments
### 4.1 Retrieval (test)
| Dataset | Split | System | MRR (95% CI) | R@1 | R@5 | R@10 | R@50 | Hit@10 |
|---|---|---|---|---|---|---|---|---|
| scifact | test | bm25 | 0.789 (0.740-0.840) | 0.696 | 0.862 | 0.912 | 0.951 | 0.925 |
| scifact | test | dense | 0.735 (0.682-0.786) | 0.613 | 0.869 | 0.912 | 0.979 | 0.920 |
| scifact | test | hybrid_wsum | 0.838 (0.794-0.882) | 0.740 | 0.906 | 0.960 | 0.993 | 0.968 |
| scifact | test | hybrid_rrf | 0.819 (0.773-0.865) | 0.724 | 0.901 | 0.950 | 0.988 | 0.963 |
| scifact | test | rerank | 0.854 (0.811-0.894) | 0.765 | 0.928 | 0.961 | 0.988 | 0.968 |
| climate_fever | test | bm25 | 0.391 (0.313-0.477) | 0.132 | 0.381 | 0.463 | 0.615 | 0.633 |
| climate_fever | test | dense | 0.399 (0.322-0.478) | 0.102 | 0.354 | 0.508 | 0.712 | 0.689 |
| climate_fever | test | hybrid_wsum | 0.497 (0.419-0.580) | 0.156 | 0.450 | 0.578 | 0.761 | 0.744 |
| climate_fever | test | hybrid_rrf | 0.465 (0.388-0.553) | 0.127 | 0.450 | 0.542 | 0.758 | 0.689 |
| climate_fever | test | rerank | 0.455 (0.377-0.541) | 0.163 | 0.465 | 0.600 | 0.758 | 0.756 |

- Why does BM25 do so much better on SciFact? Why does the re-ranker not give the best MRR on Climate-FEVER?

### 4.2 End to end (test)
| Dataset | Split | System | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 S / R / NEI | Evidence F1 | FEVER |
|---|---|---|---|---|---|---|---|
| scifact | test | majority | 0.413 (0.360-0.470) | 0.195 (0.176-0.213) | 0.58 / 0.00 / 0.00 | - | - |
| scifact | test | claim_only | 0.430 (0.370-0.487) | 0.398 (0.343-0.451) | 0.40 / 0.21 / 0.59 | - | - |
| scifact | test | zeroshot_bm25 | 0.457 (0.400-0.513) | 0.459 (0.402-0.515) | 0.51 / 0.44 / 0.43 | 0.439 | 0.380 |
| scifact | test | zeroshot_rerank | 0.447 (0.390-0.507) | 0.446 (0.388-0.505) | 0.44 / 0.45 / 0.45 | 0.370 | 0.367 |
| scifact | test | zeroshot_oracle | 0.487 (0.427-0.547) | 0.485 (0.422-0.544) | 0.46 / 0.47 / 0.53 | 0.443 | 0.440 |
| scifact | test | finetuned_bm25 | 0.710 (0.660-0.763) | 0.706 (0.651-0.756) | 0.74 / 0.68 / 0.70 | 0.624 | 0.650 |
| scifact | test | finetuned_rerank | 0.717 (0.667-0.767) | 0.713 (0.660-0.765) | 0.75 / 0.69 / 0.69 | 0.642 | 0.653 |
| scifact | test | finetuned_rerank_learned | 0.713 (0.663-0.767) | 0.709 (0.658-0.763) | 0.75 / 0.68 / 0.69 | 0.667 | 0.670 |
| scifact | test | finetuned_oracle | 0.740 (0.690-0.790) | 0.735 (0.684-0.784) | 0.78 / 0.72 / 0.71 | 0.731 | 0.707 |
| climate_fever | test | majority | 0.474 (0.387-0.555) | 0.214 (0.186-0.238) | 0.64 / 0.00 / 0.00 | - | - |
| climate_fever | test | claim_only | 0.599 (0.518-0.679) | 0.551 (0.452-0.639) | 0.69 / 0.43 / 0.53 | - | - |
| climate_fever | test | zeroshot_bm25 | 0.350 (0.277-0.431) | 0.342 (0.261-0.420) | 0.24 / 0.37 / 0.41 | 0.163 | 0.263 |
| climate_fever | test | zeroshot_rerank | 0.365 (0.285-0.438) | 0.364 (0.280-0.440) | 0.36 / 0.36 / 0.37 | 0.163 | 0.234 |
| climate_fever | test | zeroshot_oracle | 0.372 (0.292-0.453) | 0.375 (0.290-0.451) | 0.34 / 0.42 / 0.37 | 0.313 | 0.321 |
| climate_fever | test | finetuned_bm25 | 0.577 (0.489-0.657) | 0.530 (0.437-0.611) | 0.69 / 0.40 / 0.50 | 0.281 | 0.387 |
| climate_fever | test | finetuned_rerank | 0.599 (0.518-0.679) | 0.567 (0.478-0.647) | 0.72 / 0.52 / 0.46 | 0.275 | 0.387 |
| climate_fever | test | finetuned_rerank_learned | 0.569 (0.482-0.650) | 0.534 (0.447-0.612) | 0.70 / 0.49 / 0.41 | 0.288 | 0.372 |
| climate_fever | test | finetuned_oracle | 0.620 (0.540-0.701) | 0.592 (0.503-0.671) | 0.74 / 0.56 / 0.48 | 0.584 | 0.569 |

- McNemar tests: results/end_to_end/summary.md. Say that many tests were run (multiple comparisons).
- What explains the gain of fine-tuning? Why does better retrieval not change the verdict?
- Climate-FEVER: claim-only has the same accuracy as the main system (macro-F1 is close too). What does it mean?

### 4.3 Ablations (at least 3)
Choose and justify on validation; test is only reported.
| Dataset | Axis | Value | Val macro-F1 | Δ val | Test macro-F1 | Δ test | Test accuracy |
|---|---|---|---|---|---|---|---|
| scifact | retrieval | bm25 | 0.721 | -0.001 | 0.706 | -0.007 | 0.710 |
| scifact | retrieval | dense | 0.732 | +0.010 | 0.686 | -0.026 | 0.690 |
| scifact | retrieval | hybrid_wsum | 0.735 | +0.013 | 0.702 | -0.011 | 0.703 |
| scifact | retrieval | hybrid_rrf | 0.708 | -0.014 | 0.708 | -0.004 | 0.710 |
| scifact | retrieval | rerank (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | k | 1 | 0.704 | -0.018 | 0.693 | -0.019 | 0.697 |
| scifact | k | 3 | 0.726 | +0.004 | 0.714 | +0.001 | 0.717 |
| scifact | k | 5 (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | k | 10 | 0.723 | +0.001 | 0.671 | -0.042 | 0.677 |
| scifact | aggregation | max (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | aggregation | mean | 0.715 | -0.007 | 0.691 | -0.022 | 0.697 |
| scifact | aggregation | vote | 0.714 | -0.008 | 0.688 | -0.024 | 0.693 |
| scifact | aggregation | learned | 0.745 | +0.023 | 0.709 | -0.004 | 0.713 |
| scifact | unit | sentence (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | unit | passage | 0.582 | -0.140 | 0.542 | -0.171 | 0.567 |
| scifact | max_sentences | 1 | 0.655 | -0.067 | 0.601 | -0.111 | 0.610 |
| scifact | max_sentences | 3 | 0.734 | +0.012 | 0.712 | -0.001 | 0.720 |
| scifact | max_sentences | 5 (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | max_sentences | None | 0.736 | +0.014 | 0.687 | -0.026 | 0.690 |
| scifact | evidence | retrieved (base) | 0.722 | +0.000 | 0.713 | +0.000 | 0.717 |
| scifact | evidence | oracle | 0.747 | +0.025 | 0.735 | +0.023 | 0.740 |
| climate_fever | retrieval | bm25 | 0.572 | -0.062 | 0.530 | -0.036 | 0.577 |
| climate_fever | retrieval | dense | 0.626 | -0.008 | 0.501 | -0.066 | 0.540 |
| climate_fever | retrieval | hybrid_wsum | 0.625 | -0.009 | 0.463 | -0.104 | 0.511 |
| climate_fever | retrieval | hybrid_rrf | 0.603 | -0.031 | 0.537 | -0.029 | 0.569 |
| climate_fever | retrieval | rerank (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | k | 1 | 0.578 | -0.057 | 0.445 | -0.122 | 0.496 |
| climate_fever | k | 3 | 0.620 | -0.014 | 0.559 | -0.008 | 0.584 |
| climate_fever | k | 5 (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | k | 10 | 0.639 | +0.005 | 0.555 | -0.011 | 0.577 |
| climate_fever | aggregation | max (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | aggregation | mean | 0.615 | -0.019 | 0.575 | +0.008 | 0.606 |
| climate_fever | aggregation | vote | 0.580 | -0.054 | 0.537 | -0.029 | 0.584 |
| climate_fever | aggregation | learned | 0.654 | +0.020 | 0.534 | -0.033 | 0.569 |
| climate_fever | unit | sentence (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | unit | passage | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | max_sentences | 1 | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | max_sentences | 3 | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | max_sentences | 5 (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | max_sentences | None | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | evidence | retrieved (base) | 0.634 | +0.000 | 0.567 | +0.000 | 0.599 |
| climate_fever | evidence | oracle | 0.671 | +0.037 | 0.592 | +0.025 | 0.620 |

- Sentence vs passage and max_sentences have no effect on Climate-FEVER (one sentence per document).

## 5. Error analysis (2+ pages)
- Automatic categories and flags, calibration: results/error_analysis/summary.md.
- Manual categories of 120 errors: table of counts, then 3-5 examples per major category.
- What would you change to fix the biggest category?

## 6. Discussion and limitations
- Small test sets and wide intervals; over-confidence; claim-only bias; LoRA variant has no reported results.

## 7. Conclusion
