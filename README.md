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

**Try it online:** [fact-verification-843581081019.europe-west1.run.app](https://fact-verification-843581081019.europe-west1.run.app/) · **Report:** [report/report.pdf](report/report.pdf) · **Video (3 min):** [fact_verification_explained.mp4](web/public/video/fact_verification_explained.mp4)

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
- About 10 GB of free disk space for datasets, models, caches and checkpoints
- On the GPU machine, install the CUDA build of PyTorch first (see
  [pytorch.org](https://pytorch.org/get-started/locally/)), then `make install`
- Docker (optional, for the containerised demo)

---

## 3. Setup

```bash
git clone <your-repo-url>
cd <your-repo-name>

make install       # creates .venv and installs requirements.txt
make data          # downloads both datasets into data/raw/
make preprocess    # builds data/processed/ (unified format, fixed splits)
make test          # runs the unit tests (no model download needed)
make models        # downloads the Hugging Face models of the configs (once)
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

The random seed (42) is fixed in `src/preprocessing.py` and in every config, so the splits
and the experiments are always the same.

**Running all the experiments.** Each phase has one command and one config file in
`configs/`, and writes its results to `results/<phase>/`:

```bash
make bm25          # phase 2: BM25 baseline                  (CPU, seconds)
make retrieval     # phase 3: dense, hybrid, re-ranking       (GPU, a few minutes)
make train         # phase 4: fine-tune the verifier          (GPU, ~15 minutes)
make evaluate      # phases 4-5: all systems, CIs, McNemar    (GPU, a few minutes)
make ablations     # phase 6: one factor at a time            (mostly from the cache)
make errors        # phase 7: error analysis                  (CPU, seconds)
make demo          # phase 8: Gradio demo
```

`make experiments` runs phases 3 to 7 in order. Every NLI probability is cached in
`results/cache/nli/`, so running the evaluation or the ablations again is almost free.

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

| Variant | Code | Description |
|---|---|---|
| **BM25** (baseline) | `src/retrieval.py` | Sparse lexical ranking (k1 = 0.9, b = 0.4), short stopword list without negations |
| **Dense bi-encoder** | `src/dense.py` | `all-MiniLM-L6-v2`, claim and passages embedded separately, cosine similarity, cached index |
| **Hybrid** | `src/fusion.py` | Weighted fusion of min-max normalised scores (weight tuned on val) and reciprocal rank fusion |

### Stage 2 · Re-ranking

A **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `src/rerank.py`) reads the claim
and one candidate passage together and outputs a relevance score. It is more accurate than a
bi-encoder but too slow to run on the whole corpus, so it only re-orders the top 50
candidates of the hybrid retriever.

### Stage 3 · Claim verification

- **Verifier** (`src/verification.py`): `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
  (184M parameters), an NLI model that reads (evidence sentence, claim) and predicts
  entailment / contradiction / neutral, mapped to `SUPPORTS` / `REFUTES` / `NOT_ENOUGH_INFO`.
  It is used zero-shot as a baseline, then fine-tuned on our training pairs
  (`src/train_verifier.py`): gold sentences with the claim label, and hard negatives
  (other sentences of the gold abstracts, cited documents, top BM25 documents) as
  `NOT_ENOUGH_INFO`.
- **Evidence units:** the verifier reads sentences, not whole abstracts (most SciFact
  abstracts do not fit in 512 tokens with the claim): the 5 sentences of each retrieved
  document that share the most words with the claim.
- **Aggregation** (`src/verification.py`): `max` (the strongest SUPPORTS / REFUTES sentence
  decides if it passes a threshold), `mean`, `vote`, and a small learned aggregator
  (logistic regression on the sentence probabilities). Thresholds are tuned on val.
- **Parameter-efficient option:** the same verifier trained with LoRA adapters
  (`configs/verifier_lora.yaml`), compared with full fine-tuning.

> Exact checkpoints and hyperparameters are listed in `configs/*.yaml` and in the report.

---

## 6. Training

```bash
make train         # python -m src.train_verifier --config configs/verifier.yaml
make train-lora    # optional: LoRA variant, configs/verifier_lora.yaml
```

The best epoch (macro-F1 on the validation pairs) is saved in
`models/checkpoints/<run_name>/` (not in git) and the training log in
`results/training/<run_name>.json`. Default settings: 3 epochs, 16 pairs per update (4 x 4 accumulated), learning rate
2e-5 with linear warmup, max length 256, class weights in the loss, bf16/fp16 on GPU.

**Hyperparameter tuning.** The weight of the hybrid fusion, the aggregation thresholds and the
learned aggregator are chosen on the validation split only. The test split is used once,
for the final numbers.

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

**Systems compared** (`configs/end_to_end.yaml`): majority and claim-only baselines (the
claim-only model never reads evidence, so it measures how much the claims alone give away),
zero-shot NLI with BM25 or re-ranked evidence, the fine-tuned verifier with BM25 or re-ranked
evidence, with the learned aggregator, with LoRA, and both verifiers with **oracle**
evidence (gold documents first), which separates retrieval errors from verification errors.

**Statistical rigour.** Systems are compared on the **same claims** with a paired test
(McNemar), and every headline metric is reported with a bootstrap confidence interval.

**Error analysis.** We categorise 100+ errors by type, for example: *retrieval miss*,
*correct evidence but wrong label*, *ambiguous or disputed claim*, *requires multi-hop
reasoning*, *annotation noise*. We report the share of each category and discuss
representative examples.

### Results

All the numbers are on the test splits, with 95% bootstrap intervals. The full tables are in
`results/<phase>/`, and the website shows them with explanations.

**Retrieval** (claims with gold evidence: 188 for SciFact, 90 for Climate-FEVER).

| Retriever | SciFact MRR | SciFact Recall@10 | Climate-FEVER MRR | Climate-FEVER Recall@10 |
|---|---|---|---|---|
| BM25 | 0.789 (0.740-0.840) | 0.912 | 0.391 (0.313-0.477) | 0.463 |
| Dense | 0.735 (0.682-0.786) | 0.912 | 0.399 (0.322-0.478) | 0.508 |
| Hybrid, weighted scores | 0.838 (0.794-0.882) | 0.960 | 0.497 (0.419-0.580) | 0.578 |
| Hybrid, reciprocal rank fusion | 0.819 (0.773-0.865) | 0.950 | 0.465 (0.388-0.553) | 0.542 |
| Hybrid + cross-encoder | 0.854 (0.811-0.894) | 0.961 | 0.455 (0.377-0.541) | 0.600 |

**Verdict, macro-F1** (300 claims for SciFact, 137 for Climate-FEVER).

| System | SciFact | Climate-FEVER |
|---|---|---|
| Most frequent label | 0.195 (0.176-0.213) | 0.214 (0.186-0.238) |
| Claim only (TF-IDF), no evidence | 0.398 (0.343-0.451) | 0.551 (0.452-0.639) |
| Zero-shot NLI, BM25 | 0.459 (0.402-0.515) | 0.342 (0.261-0.420) |
| Zero-shot NLI, re-ranked | 0.446 (0.388-0.505) | 0.364 (0.280-0.440) |
| Zero-shot NLI, oracle documents | 0.485 (0.422-0.544) | 0.375 (0.290-0.451) |
| Fine-tuned, BM25 | 0.706 (0.651-0.756) | 0.530 (0.437-0.611) |
| **Fine-tuned, re-ranked (main system)** | 0.713 (0.660-0.765) | 0.567 (0.478-0.647) |
| Fine-tuned, learned aggregation | 0.709 (0.658-0.763) | 0.534 (0.447-0.612) |
| Fine-tuned, oracle documents | 0.735 (0.684-0.784) | 0.592 (0.503-0.671) |

**What we learned**

- Fine-tuning the verifier is what helps most, and the gain is significant on both datasets
  (McNemar, p < 0.001).
- On SciFact, giving the gold documents adds only 0.02, and 4 of the 127 errors are retrieval
  misses. The remaining errors come from the verifier.
- The better retrievers find more evidence, but the final verdict does not change
  significantly between BM25 and the re-ranked hybrid (p = 0.83 and p = 0.73).
- Reading sentence by sentence is much better than reading whole abstracts (0.713 against
  0.542 on SciFact).
- On Climate-FEVER, the claim-only baseline has the same accuracy as our system (0.599,
  McNemar p = 1.0). The words of the claims already give a lot of information about the
  label, and the test set is small, so we cannot say that our system is better there.
- The model is too confident: above 80% confidence, it is right 75% of the time on SciFact
  and 64% on Climate-FEVER (validation and test together).

---

## 8. Demo

An interactive web demo built with **Gradio**.

```bash
make demo          # or: python app.py
```

Then open `http://localhost:7860`. The demo uses the fine-tuned checkpoint if it exists, and
the zero-shot model otherwise; settings are in `configs/demo.yaml`.

**Features**

- Free-text claim input, plus a set of example claims
- Real-time retrieval and verification
- Predicted label with confidence scores
- Retrieved evidence passages with the decisive sentences highlighted
- Display of inference time and model size
- Clear error messages for empty or invalid input

---

**Website.** `make web` builds the React front end (`web/`) and starts the Python API
(`server/api.py`) on `http://localhost:8000`. It needs Node 22. The page *Data and results*
reads the files of `results/`, so it shows new experiments without any change in the code.
For development, run `python -m server.api` and `make web-dev` in two terminals.

## 9. Docker

```bash
docker build -t fact-verification .
docker run --rm -p 8080:8080 fact-verification
```

The website is then available at `http://localhost:8080` (CPU image).

**Google Cloud Run.** With `gcloud` installed and a project with billing enabled:

```bash
gcloud auth login
gcloud config set project <your-project-id>
make deploy        # REGION=europe-west1 by default
```

The service stops when nobody uses it, so the first visit after a pause is slower. It is
limited to one instance to keep the cost under control.

---

## 10. Project Structure

```
.
├── app.py                        # Gradio demo (phase 8)
├── server/api.py                 # Python API of the website
├── report/                       # report (LaTeX and PDF), `make report`
├── web/                          # website: React + Vite
├── Dockerfile, .dockerignore     # CPU image of the demo
├── Makefile                      # one command per phase (make help)
├── configs/                      # one YAML file per experiment, all with seed 42
│   ├── bm25.yaml  retrieval.yaml  verifier.yaml  verifier_lora.yaml
│   └── end_to_end.yaml  ablations.yaml  error_analysis.yaml  demo.yaml
├── data/
│   ├── raw/                      # original downloads (not in git)
│   ├── processed/                # unified format; only splits.json is in git
│   └── scripts/                  # download scripts
├── models/checkpoints/           # fine-tuned verifiers (not in git)
├── notebooks/exploration.ipynb   # dataset statistics
├── results/                      # metrics and summaries of every phase
├── src/
│   ├── preprocessing.py          # phase 1: shared schema, splits, leak check
│   ├── retrieval.py              # phase 2: BM25
│   ├── dense.py  fusion.py  rerank.py  retrieval_experiments.py   # phase 3
│   ├── verification.py  baselines.py  train_verifier.py           # phase 4
│   ├── pipeline.py  end_to_end.py  evaluation.py                  # phase 5
│   ├── ablations.py  error_analysis.py                            # phases 6-7
│   ├── download_models.py  utils.py
└── tests/                        # unit tests: preprocessing, metrics, forward passes,
                                  # training, pipeline, demo (tiny offline models)
```

---

## 11. Roadmap

- [x] Download and explore both datasets
- [x] BM25 baseline and retrieval metrics
- [x] Dense and hybrid retrieval
- [x] Cross-encoder re-ranking
- [x] Verifier fine-tuning and aggregation rules
- [x] End-to-end evaluation and significance tests
- [x] Ablations and hyperparameter study
- [ ] Error analysis: code ready, the manual categories of `errors_sample.csv` are to fill
- [x] Gradio demo
- [x] Dockerfile and unit tests
- [x] Run all experiments and fill the results tables
- [x] Website (React + Python API)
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
| Louis Bettelli | _to be defined_ |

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
