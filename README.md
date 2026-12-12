<div align="center">

# 🔎 Fact Verification with Evidence Retrieval

**A two-stage NLP pipeline that retrieves evidence for a claim, then decides whether it is supported, refuted, or unverifiable.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-enabled-yellow)
![Demo](https://img.shields.io/badge/demo-Gradio-orange)
![Docker](https://img.shields.io/badge/docker-ready-2496ed)
![Status](https://img.shields.io/badge/status-in%20progress-lightgrey)

*NLP Final Project · CentraleSupélec / ESSEC · 2026*

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Prerequisites](#2-prerequisites)
3. [Setup](#3-setup)
4. [Dataset](#4-dataset)
5. [Model Architecture](#5-model-architecture)
6. [Training](#6-training)
7. [Evaluation](#7-evaluation)
8. [Demo](#8-demo)
9. [Docker](#9-docker)
10. [Project Structure](#10-project-structure)
11. [Roadmap](#11-roadmap)
12. [Future Work](#12-future-work)
13. [Team](#13-team)
14. [References](#14-references)

---

## 1. Overview

Misinformation spreads faster than it can be checked by hand. Automated fact-checking is
therefore a two-part problem: **find** the right evidence in a large collection of
documents, then **reason** over that evidence to judge the claim. A strong verifier is
useless if retrieval misses the key passage, and a strong retriever is useless if the
verifier cannot read what it finds. This project builds both stages and **measures them
separately**, so that we can tell where a failure really comes from.

**Pipeline**

```
            ┌────────────────┐      ┌──────────────────┐      ┌──────────────────┐
  Claim ──▶ │ 1. Retrieval   │ ───▶ │ 2. Re-ranking    │ ───▶ │ 3. Verification  │ ──▶ Label + evidence
            │ BM25 / dense / │      │ cross-encoder    │      │ NLI + evidence   │     SUPPORTS
            │ hybrid (top-N) │      │ (top-k)          │      │ aggregation      │     REFUTES
            └────────────────┘      └──────────────────┘      └──────────────────┘     NOT ENOUGH INFO
```

**What we build and compare**

- **Three retrieval strategies:** sparse (BM25), dense (bi-encoder) and hybrid (score fusion).
- **A cross-encoder re-ranker** on top of the first-stage candidates.
- **A claim verifier** that reads each evidence passage, then **aggregates** the per-passage
  decisions into one label for the claim.
- **A separate evaluation of retrieval and verification**, plus an end-to-end evaluation.
- **A systematic error analysis** of at least 100 errors, grouped by cause.

**Research questions**

1. How much does each retrieval strategy contribute to final verification accuracy?
2. Does re-ranking help more than simply retrieving more passages?
3. How should evidence from several passages be combined, and how much does it matter?
4. How well does a verifier trained on one domain (scientific claims) transfer to another
   (climate claims)?

---

## 2. Prerequisites

- Python 3.10 or newer
- A CUDA-capable GPU is recommended (our experiments target a **12 GB** GPU). Retrieval
  with BM25 and the demo run on CPU.
- About 10 GB of free disk space for datasets, indexes and checkpoints
- Docker (optional, for the containerised demo)

---

## 3. Setup

```bash
git clone <your-repo-url>
cd <your-repo-name>

make install       # creates .venv and installs requirements.txt
make data          # downloads both datasets into data/raw/
make preprocess    # builds data/processed/ (unified format, fixed splits)
make test          # runs the unit tests
```

`make help` lists every command. Without `make`, the same steps are:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash data/scripts/download.sh
python -m src.preprocessing
pytest -q
```

The random seed (42) is fixed in `src/preprocessing.py`, so the splits are always the same.

---

## 4. Dataset

We use two claim-verification benchmarks from the project list, chosen for their
complementary domains and for their size, which fits our hardware budget.

| Dataset | Domain | Evidence source | Labels |
|---|---|---|---|
| **SciFact** | Scientific claims | Abstracts of research papers | `SUPPORTS` / `REFUTES` / no evidence |
| **Climate-FEVER** | Climate-change claims | Wikipedia sentences | `SUPPORTS` / `REFUTES` / `NOT_ENOUGH_INFO` / `DISPUTED` |

**SciFact.** The release has a corpus of 5,183 paper abstracts and three claim files:
train (809 claims), dev (300) and test (300). The test claims have no labels (hidden
competition set), so **the official dev is our test set**, and the official train is split
80 / 20 into train and validation (stratified by label, seed 42). Four train claims were
dropped: two repeat other train claims, and two repeat dev claims, which would otherwise
leak test claims into training. Labels are mapped `SUPPORT` → `SUPPORTS`,
`CONTRADICT` → `REFUTES`, no evidence → `NOT_ENOUGH_INFO`.

| Split | Claims | `SUPPORTS` | `REFUTES` | `NOT_ENOUGH_INFO` |
|---|---|---|---|---|
| train | 644 | 265 | 138 | 241 |
| val | 161 | 66 | 35 | 60 |
| test | 300 | 124 | 64 | 112 |

- About 41% `SUPPORTS`, 37% `NOT_ENOUGH_INFO` and 21% `REFUTES`.
- Claims are short (median 12 words). Most `SUPPORTS` / `REFUTES` claims (646 of 692) are
  verified by a single abstract, with about 2 gold sentences on average.
- Abstracts are long (median 8 sentences and 192 words, up to about 1,500 words), so the
  verifier works on sentences or truncated abstracts rather than on whole abstracts.
- Every claim also lists 1 to 5 `cited_doc_ids`: on-topic abstracts that do not necessarily
  verify it, kept as hard negatives.

**Climate-FEVER.** The dataset has 1,535 claims in a single split, each with 5 evidence
sentences taken from Wikipedia. We removed the 154 `DISPUTED` claims (kept in
`claims_disputed.jsonl` for the error analysis) and one claim that appears twice with two
different ids, so 1,380 claims are left. Since there is no official split, we made our own
(80 / 10 / 10, stratified by label, seed 42):

| Split | Claims | `SUPPORTS` | `REFUTES` | `NOT_ENOUGH_INFO` |
|---|---|---|---|---|
| train | 1,103 | 522 | 202 | 379 |
| val | 140 | 66 | 26 | 48 |
| test | 137 | 65 | 25 | 47 |

- Classes are unbalanced: about 47% `SUPPORTS`, 34% `NOT_ENOUGH_INFO` and 18% `REFUTES`.
- Claims are short (median 19 words). A `SUPPORTS` / `REFUTES` claim has between 1 and 5
  gold evidence sentences (2.5 on average), and 270 of them have only one.
- There is no separate corpus, so ours is made of the 5,240 unique evidence sentences
  (from 1,344 Wikipedia articles, median 25 words). This makes retrieval much easier than
  on the full Wikipedia, which is a limitation we discuss in the report.

**Preprocessing**

- Normalise whitespace and unicode, and keep sentence boundaries for evidence highlighting.
- Map every dataset to one shared label scheme (`SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`).
- Build a retrieval corpus per dataset and a claim file with gold evidence identifiers.
- Create fixed train, validation and test splits, and check there is **no overlap** between
  them.

**Download instructions:** `bash data/scripts/download.sh` fetches both datasets and writes
them to `data/raw/`. Processed files go to `data/processed/`.

---

## 5. Model Architecture

### Stage 1 · Evidence retrieval

| Variant | Description |
|---|---|
| **BM25** (baseline) | Sparse lexical ranking with term-frequency saturation and length normalisation |
| **Dense bi-encoder** | Claim and passages embedded independently with a sentence-embedding model, ranked by cosine similarity |
| **Hybrid** | Weighted fusion of the BM25 and dense scores (or reciprocal rank fusion) |

### Stage 2 · Re-ranking

A **cross-encoder** reads the claim and one candidate passage together and outputs a
relevance score. It is more accurate than a bi-encoder but too slow to run on the whole
corpus, so it only re-orders the top-N candidates.

### Stage 3 · Claim verification

- **Verifier:** a pre-trained NLI encoder, fine-tuned on (claim, evidence) pairs to predict
  `SUPPORTS`, `REFUTES` or `NOT_ENOUGH_INFO`.
- **Aggregation:** per-passage predictions are combined into one claim-level label. We
  compare simple rules (max confidence, majority vote) with a learned aggregator.
- **Parameter-efficient option:** LoRA fine-tuning of a small open model, to compare with
  full fine-tuning of the encoder at the same memory budget.

> Exact checkpoints and hyperparameters are listed in `configs/*.yaml` and in the report.

---

## 6. Training

```bash
# Baseline verifier
python -m src.training --config configs/baseline.yaml

# Advanced verifier (full pipeline)
python -m src.training --config configs/config.yaml

# Retrieval index construction
python -m src.inference --build-index --config configs/config.yaml
```

**Hyperparameter tuning.** We tune learning rate, batch size, number of epochs, retrieval
depth `N` and re-ranking depth `k` on the validation split only. The test split is touched
once, for final numbers.

---

## 7. Evaluation

Retrieval and verification are evaluated **separately**, then **end to end**.

| Stage | Metrics |
|---|---|
| Retrieval | Precision@k, Recall@k, MRR |
| Verification (gold evidence) | Accuracy, macro-F1, per-class confusion matrix |
| End to end | Label accuracy, evidence F1, FEVER-style score |

**Baselines (at least two)**

1. BM25 retrieval with a simple verifier (lexical or majority baseline)
2. Zero-shot NLI model on the top BM25 passages, without fine-tuning

**Ablation studies (at least three)**

1. Retrieval strategy: BM25 vs dense vs hybrid
2. With vs without cross-encoder re-ranking
3. Number of retrieved passages `k` and aggregation rule
4. Full fine-tuning vs LoRA for the verifier *(optional)*

**Statistical rigour.** Systems are compared on the **same claims** with a paired test
(McNemar), and every headline metric is reported with a bootstrap confidence interval.

**Error analysis.** We categorise 100+ errors by type, for example: *retrieval miss*,
*correct evidence but wrong label*, *ambiguous or disputed claim*, *requires multi-hop
reasoning*, *annotation noise*. We report the share of each category and discuss
representative examples.

### Results

**Retrieval (phase 2, BM25 baseline, test split).** Run with `make bm25`. Only claims with
gold evidence are evaluated (`SUPPORTS` / `REFUTES`). Settings in `configs/bm25.yaml`:
k1 = 0.9, b = 0.4, title indexed with the text, short stopword list without negations.

| Dataset | Claims | MRR (95% CI) | Recall@1 | Recall@5 | Recall@10 | Recall@50 | Hit@10 |
|---|---|---|---|---|---|---|---|
| SciFact | 188 | 0.789 (0.740-0.840) | 0.696 | 0.862 | 0.912 | 0.951 | 0.926 |
| Climate-FEVER | 90 | 0.391 (0.313-0.477) | 0.132 | 0.381 | 0.463 | 0.615 | 0.633 |

BM25 already works well on SciFact, where claims and abstracts share a lot of technical
words. On Climate-FEVER it is much weaker, even though the corpus is small: every claim comes
with 5 candidate sentences that were pre-selected because they are close to it, so the gold
sentences and the distractors use almost the same words. We expect dense retrieval and the
re-ranker to help much more there. On the validation split, indexing the title gave about
+0.04 MRR on Climate-FEVER, and the other settings changed less than the noise of a split of
about 100 claims.

**End to end.**

| System | Recall@k | Label accuracy | Macro-F1 |
|---|---|---|---|
| BM25 + baseline verifier | _TBD_ | _TBD_ | _TBD_ |
| Zero-shot NLI | _TBD_ | _TBD_ | _TBD_ |
| Dense + verifier | _TBD_ | _TBD_ | _TBD_ |
| Hybrid + re-ranker + verifier | _TBD_ | _TBD_ | _TBD_ |

*Results will be filled in once experiments are complete.*

---

## 8. Demo

An interactive web demo built with **Gradio**.

```bash
python app.py
```

Then open the local URL printed in the terminal.

**Features**

- Free-text claim input, plus a set of example claims
- Real-time retrieval and verification
- Predicted label with confidence scores
- Retrieved evidence passages with the decisive sentences highlighted
- Display of inference time and model size
- Clear error messages for empty or invalid input

---

## 9. Docker

```bash
docker build -t fact-verification .
docker run -p 7860:7860 fact-verification
```

The demo is then available at `http://localhost:7860`. For GPU inference, add
`--gpus all` (requires the NVIDIA Container Toolkit).

---

## 10. Project Structure

```
project/
├── data/
│   ├── raw/                 # original downloads
│   ├── processed/           # cleaned, unified format
│   └── scripts/             # download and preparation scripts
├── models/
│   ├── baseline.py          # BM25 + simple verifier
│   ├── advanced.py          # hybrid retrieval, re-ranker, aggregation
│   └── utils.py
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── inference.py
├── notebooks/
│   ├── exploration.ipynb    # dataset statistics
│   └── analysis.ipynb       # results and error analysis
├── configs/
│   ├── config.yaml
│   └── baseline.yaml
├── tests/
│   └── test_model.py        # preprocessing, forward pass, metrics
├── app.py                   # Gradio demo
├── Dockerfile
├── requirements.txt
├── README.md
└── report.pdf
```

---

## 11. Roadmap

- [x] Download and explore both datasets
- [x] BM25 baseline and retrieval metrics
- [ ] Dense and hybrid retrieval
- [ ] Cross-encoder re-ranking
- [ ] Verifier fine-tuning and aggregation rules
- [ ] End-to-end evaluation and significance tests
- [ ] Ablations and hyperparameter study
- [ ] Error analysis (100+ categorised errors)
- [ ] Gradio demo
- [ ] Dockerfile and unit tests
- [ ] Technical report and video presentation

---

## 12. Future Work

- Multi-hop reasoning with iterative retrieval, as in HoVer
- Scaling retrieval to a FEVER-sized corpus with approximate nearest-neighbour indexes
- Domain transfer to other claim types, such as financial claims
- Calibrated confidence scores and abstention when evidence is insufficient
- Evaluating the faithfulness of the highlighted evidence

---

## 13. Team

| Name | Role |
|---|---|
| Oscar Moulet | _to be defined_ |
| Louis _(surname)_ | _to be defined_ |

---

## 14. References

1. Thorne, J., Vlachos, A., Christodoulopoulos, C., Mittal, A. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL.
2. Wadden, D., et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP.
3. Diggelmann, T., et al. (2020). *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims.*
4. Jiang, Y., et al. (2020). *HoVer: A Dataset for Many-Hop Fact Extraction and Claim Verification.* Findings of EMNLP.
5. Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR.
6. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
7. Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
8. Nogueira, R., Cho, K. (2019). *Passage Re-ranking with BERT.*
9. Thakur, N., et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks.
10. He, P., et al. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR.
11. Hu, E., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
12. Wadden, D., et al. (2022). *MultiVerS: Improving Scientific Claim Verification with Weak Supervision and Full-Document Context.* Findings of NAACL.

*Course material: NLP 2026, Fine-tuning small open LLMs (sessions 01, 02 and 06).*
