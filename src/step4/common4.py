"""Step 4 shared pieces: the Step 3 harness (scoring, benchmarks), the lock on the
2019+ months ("holdout, seen once before"), table/json writers and trial counts.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "step3"))
import harness as h  # noqa: E402,F401
import leadlag as ll  # noqa: E402,F401

ROOT = h.ROOT
TABLES = h.TABLES
RESULTS = h.RESULTS
CACHE = ROOT / "data/processed/step4"
AUSTIN = ROOT / "data/raw/austin"
WINNER4 = RESULTS / "step4_winner.json"
N_TRIALS = 66                     # Step 3 (36) + Tracks A, B, C (10 each)
ALPHA_BAR = 1.5
HOLD_LABEL = "holdout, seen once before"


def winner4_committed() -> bool:
    if not WINNER4.exists():
        return False
    rel = str(WINNER4.relative_to(ROOT))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT,
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return tracked and clean


def panel(mode: str) -> pd.DataFrame:
    """Bond panel: 'dev' = Step 3 dev cut; 'holdout' needs the committed Step 4 winner."""
    if mode == "holdout" and not winner4_committed():
        raise RuntimeError("2019+ is locked: commit results/step4_winner.json first")
    return h.panel(mode)


def save_rows(name: str, rows) -> pd.DataFrame:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / f"step4_{name}.csv", index=False)
    return df


def save_json(name, obj):
    (TABLES / f"step4_{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def load_json(name):
    return json.loads((TABLES / f"step4_{name}.json").read_text())
