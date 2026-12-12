# Shortcuts for the usual commands. Run them from the repository root, e.g. `make test`.
# Everything runs inside a local virtual environment (.venv, ignored by git).
# Notebooks: open them in VS Code and pick the .venv kernel (ipykernel is in requirements).

PYTHON ?= python3
VENV   := .venv
PY     := $(VENV)/bin/python

.PHONY: help install data preprocess scifact climate_fever bm25 test all clean

help:  ## Show this list
	@grep -E '^[a-z0-9_]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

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

test: $(PY)  ## Run the unit tests
	$(PY) -m pytest -q

all: install data preprocess test bm25  ## Full setup from a fresh clone

clean:  ## Delete the generated files in data/processed/ (keeps the committed splits.json)
	find data/processed -mindepth 2 -type f ! -name splits.json -delete
