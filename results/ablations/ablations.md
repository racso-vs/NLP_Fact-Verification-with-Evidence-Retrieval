Base system: {'model': 'finetuned', 'retrieval': 'rerank', 'evidence': 'retrieved', 'k': 5, 'unit': 'sentence', 'max_sentences': 5, 'use_title': {'scifact': False, 'climate_fever': True}, 'aggregation': 'max', 'threshold': 'tune'}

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
