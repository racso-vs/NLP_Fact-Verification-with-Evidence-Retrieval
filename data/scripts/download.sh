#!/usr/bin/env bash
# Download all datasets into data/raw/ (run from the repository root).
set -euo pipefail
PY="$(command -v python3 || command -v python)"
"$PY" data/scripts/download_data.py "$@"
