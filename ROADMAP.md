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
| 3 | **Advanced retrieval** ⬅ *next* | Dense bi-encoder, hybrid fusion, cross-encoder re-ranking | 3 sessions | Experimentation |
| 4 | **Claim verification** | Zero-shot NLI baseline, fine-tuned verifier, evidence aggregation | 3-4 sessions | Implementation |
| 5 | **End-to-end evaluation** | Full pipeline metrics, confidence intervals, paired tests | 1-2 sessions | Experimentation |
| 6 | **Ablations and tuning** | 3+ ablations, hyperparameter study | 2 sessions | Experimentation (28 pts with 5) |
| 7 | **Error analysis** | 100+ categorised errors, quantitative and qualitative analysis | 2 sessions | Error analysis (15 pts) |
| 8 | **Demo, Docker, tests** | Gradio app, Dockerfile, unit tests | 2-3 sessions | Demo (10), Docker (5), Docs (5) |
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

## Part 2 · Next task in detail: data exploration and preprocessing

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

**Then → Phase 2 (BM25 baseline).** That phase needs the unified corpus and claim files above.

---

## Open questions

- [ ] Deadline and team approval from Prof. Dallard (mail sent).
- [ ] Hardware limits: which dense and cross-encoder models fit comfortably on 12 GB (decide in phase 3).
- [ ] Optional extension if we are ahead of schedule: HoVer (multi-hop) or a FEVER subset.
