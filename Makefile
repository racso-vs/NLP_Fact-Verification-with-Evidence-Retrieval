# Shortcuts for the usual commands. Run them from the repository root, e.g. `make test`.
# Everything runs inside a local virtual environment (.venv, ignored by git).
# Notebooks: open them in VS Code and pick the .venv kernel (ipykernel is in requirements).

PYTHON ?= python3
# Apple Silicon (MPS): run on the CPU the few operations the Mac GPU does not support yet,
# instead of crashing. No effect on Linux / CUDA machines.
export PYTORCH_ENABLE_MPS_FALLBACK := 1
VENV   := .venv
PY     := $(VENV)/bin/python

.PHONY: help install data preprocess scifact climate_fever bm25 models retrieval train train-lora \
        evaluate ablations errors demo experiments docker-build docker-run test all clean

help:  ## Show this list
	@grep -E '^[a-z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

$(PY):
	$(PYTHON) -m venv $(VENV)

install: $(PY)  ## Create .venv and install requirements.txt
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data: $(PY)  ## Download both raw datasets into data/raw/ (skips what is already there)
	$(PY) data/scripts/download_data.py

preprocess: $(PY)  ## Build data/processed/ for both datasets
	$(PY) -m src.preprocessing

scifact: $(PY)  ## Build data/processed/scifact only
	$(PY) -m src.preprocessing scifact

climate_fever: $(PY)  ## Build data/processed/climate_fever only
	$(PY) -m src.preprocessing climate_fever

bm25: $(PY)  ## Phase 2: BM25 retrieval baseline (metrics in results/bm25/)
	$(PY) -m src.retrieval --config configs/bm25.yaml

models: $(PY)  ## Download every Hugging Face model of the configs (once, needs internet)
	$(PY) -m src.download_models

retrieval: $(PY)  ## Phase 3: BM25, dense, hybrid and re-ranking (results/retrieval/)
	$(PY) -m src.retrieval_experiments --config configs/retrieval.yaml

train: $(PY)  ## Phase 4: fine-tune the verifier (GPU recommended, models/checkpoints/)
	$(PY) -m src.train_verifier --config configs/verifier.yaml

train-lora: $(PY)  ## Phase 4 (optional): same verifier with LoRA adapters
	$(PY) -m src.train_verifier --config configs/verifier_lora.yaml

evaluate: $(PY)  ## Phases 4-5: baselines, zero-shot, fine-tuned, oracle (results/end_to_end/)
	$(PY) -m src.end_to_end --config configs/end_to_end.yaml

ablations: $(PY)  ## Phase 6: one-factor ablations (results/ablations/)
	$(PY) -m src.ablations --config configs/ablations.yaml

errors: $(PY)  ## Phase 7: error analysis of the main system (results/error_analysis/)
	$(PY) -m src.error_analysis --config configs/error_analysis.yaml

experiments: retrieval train evaluate ablations errors  ## Phases 3 to 7 in order

demo: $(PY)  ## Phase 8: Gradio demo on http://localhost:7860
	$(PY) app.py

docker-build:  ## Build the demo image
	docker build -t fact-verification .

docker-run:  ## Run the demo image on http://localhost:7860
	docker run --rm -p 7860:7860 fact-verification

test: $(PY)  ## Run the unit tests
	$(PY) -m pytest -q

all: install data preprocess test bm25  ## Full setup from a fresh clone

clean:  ## Delete the generated files in data/processed/ (keeps the committed splits.json)
	find data/processed -mindepth 2 -type f ! -name splits.json -delete
