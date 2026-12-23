# Shortcuts for the usual commands. Run them from the repository root, e.g. `make test`.
# Everything runs inside a local virtual environment (.venv, ignored by git).
# Notebooks: open them in VS Code and pick the .venv kernel (ipykernel is in requirements).

PYTHON ?= python3
# Apple Silicon (MPS): run on the CPU the few operations the Mac GPU does not support yet,
# instead of crashing. No effect on Linux / CUDA machines.
export PYTORCH_ENABLE_MPS_FALLBACK := 1
# Show the progress at once, also when the output goes through `tee`.
export PYTHONUNBUFFERED := 1
VENV   := .venv
REGION ?= europe-west1
PY     := $(VENV)/bin/python

.PHONY: help install data preprocess scifact climate_fever bm25 models retrieval train train-lora \
        evaluate ablations errors demo experiments report web web-build web-dev deploy docker-build docker-run test all clean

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

report: $(PY)  ## Report: report/report.pdf, and its pages for the website (LaTeX and poppler needed)
	$(PY) report/figures.py
	cd report && latexmk -pdf -interaction=nonstopmode report.tex && latexmk -c
	rm -rf web/public/report && mkdir -p web/public/report && cp report/report.pdf web/public/report/
	pdftoppm -r 110 -png report/report.pdf web/public/report/page

web-build:  ## Website: build the React front end (needs Node 22)
	cd web && npm ci && npm run build

web: $(PY) web-build  ## Website on http://localhost:8000 (React + Python API)
	$(PY) -m server.api

web-dev:  ## Website: front end with live reload on :5173 (run the API in another terminal)
	cd web && npm install && npm run dev

deploy:  ## Website: put it online on Google Cloud Run (gcloud installed, project chosen)
	gcloud run deploy fact-verification --source . --region $(REGION) --allow-unauthenticated \
	  --memory 4Gi --cpu 2 --concurrency 8 --max-instances 1

docker-build:  ## Build the demo image
	docker build -t fact-verification .

docker-run:  ## Run the demo image on http://localhost:8080
	docker run --rm -p 8080:8080 fact-verification

test: $(PY)  ## Run the unit tests
	$(PY) -m pytest -q

all: install data preprocess test bm25  ## Full setup from a fresh clone

clean:  ## Delete the generated files in data/processed/ (keeps the committed splits.json)
	find data/processed -mindepth 2 -type f ! -name splits.json -delete
