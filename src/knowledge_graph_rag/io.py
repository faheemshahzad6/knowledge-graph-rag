"""Results files: JSON with run settings and library versions, and no local paths."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "corpus"
RESULTS_DIR = ROOT / "results"


def versions() -> dict:
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for pkg in ("gliner", "mlx-lm", "sentence-transformers", "networkx", "rapidfuzz", "torch"):
        out[pkg] = version(pkg)
    return out


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())
