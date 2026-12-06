"""Download the SciFact and Climate-FEVER datasets into data/raw/.

Usage (from the repository root):
    python data/scripts/download_data.py            # both datasets
    python data/scripts/download_data.py scifact    # one dataset
"""
from __future__ import annotations

import json
import sys
import tarfile
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"

# Official release of SciFact (Wadden et al., 2020), see github.com/allenai/scifact
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
# Climate-FEVER (Diggelmann et al., 2020) on the Hugging Face Hub
CLIMATE_FEVER_HF_ID = "tdiggelm/climate_fever"


def download_scifact() -> None:
    """Download and extract SciFact (corpus + claims train/dev/test)."""
    out_dir = RAW_DIR / "scifact"
    if (out_dir / "corpus.jsonl").exists():
        print(f"[scifact] already present in {out_dir}, skipping")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "data.tar.gz"
    print(f"[scifact] downloading {SCIFACT_URL}")
    urllib.request.urlretrieve(SCIFACT_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(out_dir)
    archive.unlink()
    # The archive extracts into a nested "data/" folder: flatten it.
    nested = out_dir / "data"
    if nested.is_dir():
        for f in nested.iterdir():
            f.rename(out_dir / f.name)
        nested.rmdir()
    print(f"[scifact] done -> {sorted(p.name for p in out_dir.iterdir())}")


def download_climate_fever() -> None:
    """Download Climate-FEVER through the `datasets` library and save as JSONL."""
    from datasets import load_dataset  # imported here so SciFact works without it

    out_file = RAW_DIR / "climate_fever" / "climate_fever.jsonl"
    if out_file.exists():
        print(f"[climate-fever] already present at {out_file}, skipping")
        return
    out_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"[climate-fever] downloading {CLIMATE_FEVER_HF_ID}")
    try:
        ds = load_dataset(CLIMATE_FEVER_HF_ID)
    except Exception:  # newer `datasets` versions need this for script-based datasets
        ds = load_dataset(CLIMATE_FEVER_HF_ID, trust_remote_code=True)
    with out_file.open("w", encoding="utf-8") as f:
        for split in ds:
            for row in ds[split]:
                row = dict(row)
                row["split"] = split
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[climate-fever] done -> {out_file}")


def main(targets: list[str]) -> None:
    targets = targets or ["scifact", "climate_fever"]
    if "scifact" in targets:
        download_scifact()
    if "climate_fever" in targets:
        download_climate_fever()


if __name__ == "__main__":
    main(sys.argv[1:])
