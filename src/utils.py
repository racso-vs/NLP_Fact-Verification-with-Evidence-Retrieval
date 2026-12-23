"""Small helpers shared by the experiment scripts (config, seed, device, timing)."""
from __future__ import annotations

import json
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file."""
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix the seed of python, numpy and torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _macos_major() -> int:
    """Major macOS version (14 for Sonoma, 15 for Sequoia), 0 when not on a Mac."""
    import platform

    release = platform.mac_ver()[0]
    try:
        return int(release.split(".")[0]) if release else 0
    except ValueError:
        return 0


def get_device(name: str | None = "auto") -> str:
    """``"auto"`` -> cuda if available, then mps (Apple GPU), else cpu.

    The environment variable ``DEVICE`` (cpu, cuda, mps) overrides every config.
    Recent PyTorch builds call Metal functions that only exist from macOS 15, and crash the
    whole process on macOS 14 (``-[MPSNDArray arrayViewWithShape:strides:]: unrecognized
    selector``). So on macOS 14 or older, "auto" uses the CPU instead of the Mac GPU.
    """
    forced = os.environ.get("DEVICE")
    if forced:
        return forced
    if name and name != "auto":
        return name
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        if _macos_major() >= 15:
            return "mps"
        print("macOS < 15: the Mac GPU (MPS) is not usable with this PyTorch, using the CPU")
    return "cpu"


def safe_name(text: str) -> str:
    """A model name usable in a file name ("org/model-v1" -> "org__model-v1")."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", text)


def write_json(path: str | Path, data: Any) -> None:
    """Write indented JSON, creating parent folders if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """``with timer() as t: ...`` then ``t["seconds"]``."""
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
