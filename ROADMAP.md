# Roadmap

Project: **Fact Verification with Evidence Retrieval** (SciFact + Climate-FEVER)
Team: Oscar, Louis · Hardware: local 12 GB GPU

> **Deadline: to be confirmed** (question sent to Prof. Dallard). Phases below are sized in
> *work sessions* (about 2-3 hours each) so we can map them onto real dates once we know the
> deadline. Keep one spare week at the end as a buffer.

---

## Part 1 · Global plan

| # | Phase | Main outputs | Effort | Grade link |
|---|---|---|---|---|
| 0 | **Setup** ✅ | Topic chosen, repo, mail to professor, datasets downloaded | done | – |
| 1 | **Data exploration and preprocessing** ✅ | Unified data format, fixed splits, statistics notebook | 2 sessions | Implementation, Report |
| 2 | **Retrieval baselines** ✅ | BM25 index, Recall@k / MRR on both datasets | 2 sessions | Experimentation |
| 3 | **Advanced retrieval** 🧪 *code ready, to run* | Dense bi-encoder, hybrid fusion, cross-encoder re-ranking | 3 sessions | Experimentation |
| 4 | **Claim verification** 🧪 *code ready, to run* | Zero-shot NLI baseline, fine-tuned verifier, evidence aggregation | 3-4 sessions | Implementation |
| 5 | **End-to-end evaluation** 🧪 *code ready, to run* | Full pipeline metrics, confidence intervals, paired tests | 1-2 sessions | Experimentation |
| 6 | **Ablations and tuning** 🧪 *code ready, to run* | 3+ ablations, hyperparameter study | 2 sessions | Experimentation (28 pts with 5) |
| 7 | **Error analysis** 🧪 *code ready, manual part to do* | 100+ categorised errors, quantitative and qualitative analysis | 2 sessions | Error analysis (15 pts) |
| 8 | **Demo, Docker, tests** ✅ *(Docker image to build once)* | Gradio app, Dockerfile, unit tests | 2-3 sessions | Demo (10), Docker (5), Docs (5) |
| 9 | **Report and video** | PDF report (5-10 pages, 10+ papers), 10-15 min video | 3-4 sessions | Report (15), Presentation |
| 10 | **Final check and submission** | Clean repo, fresh-clone test, email to the professor | 1 session | everything |

**Rule for every phase:** start simple, get a working baseline first, improve second. Every
experiment must be reproducible from a config file with a fixed seed.

### Phase details (overview)

**1 · Data exploration and preprocessing** → detailed in Part 2.

**2 · Retrieval baselines**
- BM25 over the corpus of each dataset (e.g. `rank_bm25`).
- Metrics: Precision@k, Recall@k, MRR for k in {1, 5, 10, 20, 50}.
- Result: the first numbers for the report, and the retrieval floor for the rest of the project.
- **Done:** `src/retrieval.py`, `src/evaluation.py`, `configs/bm25.yaml`, `make bm25`. Test
  MRR 0.789 on SciFact and 0.391 on Climate-FEVER (details in the README). The rankings
  (top 100 per claim) are saved in `results/bm25/runs/` for the re-ranker of phase 3.

**3 · Advanced retrieval**
- Dense retrieval with a sentence-embedding model, cosine similarity, a precomputed index.
- Hybrid: weighted score fusion and reciprocal rank fusion; tune the weight on validation.
- Cross-encoder re-ranking of the top-N candidates (choose N so it fits the GPU and time).
- Retrieval is always evaluated **separately from** verification.

**4 · Claim verification**
- Baseline 1: lexical or majority baseline. Baseline 2: zero-shot NLI model on top-k passages.
- Fine-tune an NLI encoder on (claim, evidence) pairs. LoRA variant as optional comparison
  (course sessions 01 and 02).
- Aggregation of per-passage predictions into a claim label: max confidence, majority vote,
  then optionally a small learned aggregator.
- Verify with **gold evidence first** (upper bound), then with **retrieved evidence**.

**5 · End-to-end evaluation**
- Full pipeline on the test splits: label accuracy, macro-F1, evidence F1.
- Paired significance test (McNemar) between systems, bootstrap confidence intervals.

**6 · Ablations and tuning**
- At least three ablations: retriever type, with/without re-ranking, k and aggregation rule.
- Hyperparameter choices justified on the validation split only. Test split used once.

**7 · Error analysis**
- Collect 100+ errors, define a taxonomy (retrieval miss, right evidence but wrong label,
  ambiguous or disputed claim, multi-sentence reasoning, annotation noise, ...).
- Count per category, then discuss 3-5 representative examples per major category.

**8 · Demo, Docker, tests**
- Gradio: claim input, example claims, label with confidence, highlighted evidence, inference
  time and model size, error handling.
- Dockerfile builds and runs the demo. Unit tests for preprocessing, a model forward pass and
  the metrics. Type hints and docstrings everywhere.

**9 · Report and video**
- Report sections: abstract, introduction, related work (10+ papers), methodology, experiments,
  error analysis (2+ pages), discussion, conclusion. Start writing during phase 4, not after.
- Video: 10-15 minutes, live demo included.

**10 · Final check**
- Fresh clone on a clean machine, follow the README line by line, `docker build` and run,
  `pytest` passes, report and video links ready, send to Prof. Dallard.

---

## Part 1b · Running phases 3 to 8 on the GPU machine

All the code of phases 3 to 8 is written and tested (tiny offline models in `tests/`). What is
left is to run it with the real models, on the 12 GB GPU, in this order:

1. `make install` (after installing the CUDA build of PyTorch), then `make test`.
2. `make models`: downloads the 4 Hugging Face models once (about 1 GB).
3. `make retrieval`: phase 3 (results in `results/retrieval/summary.md`).
4. `make train`: fine-tunes the verifier (~15 min), then optionally `make train-lora`.
5. `make evaluate`: every system with CIs and McNemar tests (`results/end_to_end/summary.md`).
6. `make ablations` and `make errors`.
7. Fill the `manual_category` column of `results/error_analysis/errors_sample.csv` (100+
   errors), then copy the tables into the README and the report.
8. `make demo` to check the demo, then `make docker-build` and `make docker-run`.

Commit the metric files (`results/**/*.json`, `*.md`, `*.csv`); the runs, predictions and
caches are ignored by git and can be regenerated.

---

## Part 2 · Phase 1 in detail: data exploration and preprocessing ✅

> Done: PRs #1 (Climate-FEVER), #2 (SciFact) and #3 (clearer error for unknown SciFact labels).

**Goal:** turn the two raw datasets into one clean, unified format with fixed splits, and
produce the statistics that go in the README and the report.
**Estimated effort:** 2 work sessions, in parallel (one dataset each).
**Pre-requisite:** everything is already in `data/raw/` after `bash data/scripts/download.sh`.

### 2.0 Agree on the shared format first (together, 30 minutes)

Both of us must produce the same schema, otherwise phases 2-4 will have to handle two formats.

**Claims** `data/processed/<dataset>/claims_<split>.jsonl`, one JSON object per line:

```json
{
  "id": "scifact-123",
  "dataset": "scifact",
  "claim": "text of the claim",
  "label": "SUPPORTS",
  "evidence": [{"doc_id": "4983", "sent_ids": [2, 5]}]
}
```

**Corpus** `data/processed/<dataset>/corpus.jsonl`:

```json
{"doc_id": "4983", "title": "...", "sentences": ["...", "..."]}
```

**Labels:** `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO` (`NOT_ENOUGH_INFO` claims have `"evidence": []`).

**Splits:** stored as small ID lists in `data/processed/<dataset>/splits.json` (these files **are**
committed, so we both evaluate on exactly the same claims; one file per dataset avoids merge
conflicts). Fixed seed: `42`.

### 2.1 SciFact → **Oscar**

Raw files: `data/raw/scifact/` (`corpus.jsonl` 5,183 abstracts; claims train 809, dev 300,
test 300).

- [x] Inspect the raw fields: claims have `id`, `claim`, `evidence`, `cited_doc_ids`; check
      how the abstract is stored in the corpus (list of sentences).
- [x] Map labels: `SUPPORT` → `SUPPORTS`, `CONTRADICT` → `REFUTES`, claims with empty
      `evidence` → `NOT_ENOUGH_INFO`.
- [x] **`claims_test.jsonl` has no labels** (hidden competition test). Do not use it for
      evaluation.
- [x] Splits: official **train** (809) → our train and validation (suggested 80/20,
      stratified by label); official **dev** (300) → our **test**.
- [x] Check: count claims per label per split; for `NOT_ENOUGH_INFO` claims, look at what
      `cited_doc_ids` contains and decide how to handle it. → Kept as hard negatives;
      4 duplicate train claims dropped (2 of them repeat dev claims); see the docstring.
- [x] Write `corpus.jsonl` and the three claim files in the shared format.

### 2.2 Climate-FEVER → **Louis**

Raw file: `data/raw/climate_fever/climate_fever.jsonl` (1,535 claims, all in one split).
Fields: `claim`, `claim_id`, `claim_label` (integer), `evidences` (list with an evidence
sentence, its Wikipedia article and its own label).

- [x] **Confirm the label mapping** in the dataset card on Hugging Face
      (`tdiggelm/climate_fever`). The counts are 654 / 253 / 474 / 154 for labels 0 / 1 / 2 / 3.
      Example claims in the file are consistent with 0 = SUPPORTS, 1 = REFUTES,
      2 = NOT_ENOUGH_INFO, 3 = DISPUTED, but check the card.
- [x] **`DISPUTED` claims** (154): exclude them from the main 3-class evaluation, keep them in
      a separate file for the error analysis. Document this choice.
- [x] **No separate corpus exists.** Build one from the evidence sentences of all claims
      (deduplicated, one passage per `evidence_id`, keep the article title). Retrieval is therefore easier than on the full
      Wikipedia: **note this limitation for the report.**
- [x] Splits: no official split, so create ours: 80 / 10 / 10 (train / validation / test),
      stratified by label, seed 42. Check for duplicate claims across splits.
- [x] Gold evidence for a claim: the evidence sentences whose own label is `SUPPORTS` or
      `REFUTES`.
- [x] Write `corpus.jsonl` and the three claim files in the shared format.

### 2.3 Shared deliverables (both)

- [x] `src/preprocessing.py`: **skeleton provided** (shared helpers done and tested; implement
      `build_scifact` and `build_climate_fever`, the TODO lists are in their docstrings).
- [x] `notebooks/exploration.ipynb`: **skeleton provided**; complete the TODO cells and the
      written conclusions. For each dataset, number of claims and documents per
      split, label distribution, claim length (tokens), number of gold evidence sentences per
      claim, abstract/passage length.
- [x] **Leak check:** no claim ID in more than one split, no identical claim text across splits.
- [x] `tests/test_preprocessing.py`: helper tests provided; un-skip and fill the test on the
      real processed files (label mapping, schema of every line, no overlap between splits).
- [x] README: fill the Dataset section with the real numbers (replace the "see notebook" note).

### 2.4 Working method

- One branch each: `data/scifact` (Oscar), `data/climate-fever` (Louis). Pull request into
  `main`, **reviewed by the other person** before merging.
- Do not commit `data/raw/` or the corpus files; do commit `data/processed/<dataset>/splits.json` and code.
- Commit messages in English, short and specific.

### 2.5 Definition of done

- Running `python -m src.preprocessing` from a fresh clone (after `download.sh`) recreates
  `data/processed/` for both datasets.
- Both datasets use the same schema and the same three labels.
- Both `splits.json` files are committed; the leak check and unit tests pass.
- The exploration notebook runs top to bottom without errors, with a short written
  conclusion for each dataset (class imbalance, anything surprising).

**Then → Phase 2 (BM25 baseline),** detailed in Part 3.

---

## Part 3 · Next task in detail: Phase 2, BM25 retrieval baseline

**Goal:** the first retrieval numbers of the project. For every claim with gold evidence, rank
the corpus with BM25 and measure how often the gold documents come out on top. These numbers
are the floor that dense retrieval, hybrid fusion and re-ranking (phase 3) must beat.
**Estimated effort:** 2 work sessions, in parallel.
**Split of the work:** by component, not by dataset: thanks to the shared schema the same
code runs on SciFact and Climate-FEVER.

### 3.0 Agree on the interface first (together, 10 minutes)

Both modules must fit together without either of us waiting for the other.

- **Retriever output:** `search(claim: str, k: int) -> list[tuple[str, float]]`, a list of
  `(doc_id, score)` sorted by decreasing score, at most `k` items.
- **Metrics input:** `ranked: dict[str, list[str]]` (claim id -> doc ids in rank order) and
  `gold: dict[str, set[str]]` (claim id -> gold doc ids).
- **Which claims:** only `SUPPORTS` / `REFUTES` claims. `NOT_ENOUGH_INFO` claims have no gold
  evidence, so they are left out of the retrieval evaluation (state it in the README).
- **Unit of retrieval:** a document of `corpus.jsonl`: an abstract for SciFact, a single
  sentence for Climate-FEVER. Sentence selection inside an abstract is phase 4.
- **Values of k:** 1, 5, 10, 20, 50.
- **Where to evaluate:** tune on **val**, report **test** once, in the final table.

### 3.1 BM25 retriever → **Oscar**

Branch `retrieval/bm25`, file `src/retrieval.py`.

- [ ] Add the BM25 library to `requirements.txt` (e.g. `rank_bm25`), or write BM25 by hand
      (course session 06 gives the formula); either way, explain the choice in the report.
- [ ] Tokenizer: lowercase, strip punctuation, optional English stopword removal and
      stemming (switch on/off with a parameter: it is a cheap ablation for later).
- [ ] Text of a document = title + sentences (title on/off is another parameter).
- [ ] `BM25Retriever(corpus, k1=1.5, b=0.75, ...)` built from `read_jsonl(corpus.jsonl)`,
      with `search(claim, k)` following the interface above. Ties broken by `doc_id` so the
      ranking is deterministic.
- [ ] Tests `tests/test_retrieval.py`: on a mini-corpus of 4-5 documents, the document that
      shares the claim's rare words comes first; scores are sorted; at most `k` results;
      `k` larger than the corpus works; the tokenizer handles empty strings and unicode.
- [ ] Type hints and docstrings, like `src/preprocessing.py`.

### 3.2 Retrieval metrics → **Louis**

Branch `retrieval/metrics`, file `src/evaluation.py`.

- [ ] `precision_at_k`, `recall_at_k` (share of the gold documents found in the top k) and
      `mrr` (reciprocal rank of the first gold document, 0 if none in the ranking), each for
      one claim, plus a function averaging over all claims for several values of k at once.
- [ ] `bootstrap_ci(values, n=1000, alpha=0.05, seed=42)`: 95% confidence interval of a mean,
      reused later for every metric of the project.
- [ ] Decide and document the edge cases: claim with no gold document (skip or raise?),
      ranking shorter than k, duplicate doc ids in a ranking.
- [ ] Tests `tests/test_evaluation.py`: hand-computed values on 2-3 fake rankings, the edge
      cases above, the bootstrap interval is deterministic with a seed and contains the mean.
- [ ] No need to wait for BM25: test with made-up rankings.

### 3.3 Putting it together (whoever finishes first, after both PRs are merged)

- [ ] `src/run_retrieval.py` (`python -m src.run_retrieval`): for each dataset, build the
      retriever, rank the val and test claims, compute all metrics with confidence intervals,
      and save them to `results/retrieval_bm25.json` plus a small Markdown table.
- [ ] Settings (`k1`, `b`, tokenizer options, values of k) in `configs/baseline.yaml`, read by
      the script, so the run is reproducible from one command.
- [ ] Small tuning on **val**: a grid over `k1` in {0.9, 1.2, 1.5, 2.0} and `b` in
      {0.4, 0.6, 0.75, 0.9}, keep the best Recall@10, then evaluate it once on test.
- [ ] Add `make retrieval` to the Makefile, and fill the BM25 line of the results table in the
      README.
- [ ] A few lines for the report: which dataset is harder and why (long abstracts vs single
      sentences, the pre-selected Climate-FEVER corpus), and Recall@k as the ceiling of the
      whole pipeline: a claim whose evidence is not retrieved cannot be verified correctly.

### 3.4 Definition of done

- `python -m src.run_retrieval` from a fresh clone (after `make data preprocess`) writes the
  results for both datasets, val and test.
- All tests pass; both new modules are typed and documented.
- The README table has the BM25 numbers (test split, with confidence intervals).
- Each PR is reviewed by the other person before merging.

**Then → Phase 3 (dense, hybrid and re-ranking),** which reuses the same interface and the
same metrics, so every new retriever is compared to BM25 on exactly the same claims.

---

## Open questions

- [ ] Deadline and team approval from Prof. Dallard (mail sent).
- [ ] Hardware limits: which dense and cross-encoder models fit comfortably on 12 GB (decide in phase 3).
- [ ] Optional extension if we are ahead of schedule: HoVer (multi-hop) or a FEVER subset.
