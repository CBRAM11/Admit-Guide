"""Input drift monitoring.

The service appends each scored profile (no names, emails or free text) to
``var/profiles.jsonl``. This module compares those live profiles with the applicant profiles
the model was trained on, using the Population Stability Index (PSI) per feature:

* PSI < 0.1: stable
* 0.1 to 0.25: moderate shift, worth a look
* PSI > 0.25: major shift, consider retraining

Usage:
    uv run python -m admit_guide.drift            # writes reports/drift_report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_LOG = Path(os.environ.get("ADMIT_GUIDE_PROFILE_LOG", REPO_ROOT / "var" / "profiles.jsonl"))
REPORT = REPO_ROOT / "reports" / "drift_report.md"

NUMERIC = [
    "gre",
    "gpa",
    "research_pubs",
    "research_months",
    "work_years",
    "sop_strength",
    "lor_strength",
    "undergrad_tier",
]
CATEGORICAL = ["field", "is_international"]
MODERATE, MAJOR = 0.1, 0.25

_lock = threading.Lock()


def log_profile(profile, source: str) -> None:
    """Append one scored profile. Set ADMIT_GUIDE_PROFILE_LOG=off to disable."""
    if os.environ.get("ADMIT_GUIDE_PROFILE_LOG", "").lower() == "off":
        return
    row = {k: v for k, v in asdict(profile).items() if k in NUMERIC + CATEGORICAL}
    row.update(at=datetime.now(UTC).isoformat(timespec="seconds"), source=source)
    path = Path(os.environ.get("ADMIT_GUIDE_PROFILE_LOG", PROFILE_LOG))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass  # monitoring must never break a prediction


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of ``actual`` against ``expected`` (numeric)."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: compare on its distinct values instead
        return psi_categorical(expected.astype(str), actual.astype(str))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    return _psi_from_shares(e, a)


def psi_categorical(expected, actual) -> float:
    cats = sorted(set(expected) | set(actual))
    e = pd.Series(expected).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a = pd.Series(actual).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_shares(e, a)


def _psi_from_shares(e: np.ndarray, a: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(e, eps, None)
    a = np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    if value > MAJOR:
        return "major shift"
    if value > MODERATE:
        return "moderate shift"
    return "stable"


def compare(reference: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC:
        rows.append((col, psi(reference[col], live[col]), reference[col].mean(), live[col].mean()))
    for col in CATEGORICAL:
        rows.append(
            (col, psi_categorical(reference[col].astype(str), live[col].astype(str)), None, None)
        )
    out = pd.DataFrame(rows, columns=["feature", "psi", "training_mean", "live_mean"])
    out["status"] = out["psi"].map(status)
    return out.round(3)


def reference_profiles() -> pd.DataFrame:
    """One row per simulated applicant, as seen in training."""
    from admit_guide.train import load_applications

    apps = load_applications()
    return apps.drop_duplicates("applicant_id")[NUMERIC + CATEGORICAL]


def render(table: pd.DataFrame, n_live: int, window: str) -> str:
    worst = table.loc[table["psi"].idxmax()]
    verdict = (
        "No meaningful drift."
        if worst["psi"] <= MODERATE
        else f"Largest shift: **{worst['feature']}** (PSI {worst['psi']}, {worst['status']})."
    )
    return (
        f"# Input drift report\n\nGenerated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC from "
        f"{n_live:,} logged profiles ({window}) against the training applicants.\n\n"
        f"{verdict}\n\nPSI under {MODERATE} is stable, {MODERATE}-{MAJOR} is a moderate shift, "
        f"over {MAJOR} suggests retraining.\n\n{table.to_markdown(index=False)}\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare live profiles with training data")
    parser.add_argument("--log", type=Path, default=PROFILE_LOG)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--min-rows", type=int, default=50)
    args = parser.parse_args(argv)

    if not args.log.exists():
        print(f"No profile log at {args.log}; nothing to compare yet.")
        return 0
    live = pd.read_json(args.log, lines=True)
    if len(live) < args.min_rows:
        print(f"Only {len(live)} logged profiles; need {args.min_rows} for a meaningful report.")
        return 0
    table = compare(reference_profiles(), live)
    window = f"{live['at'].min()} to {live['at'].max()}" if "at" in live else "all"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(table, len(live), window))
    print(table.to_string(index=False))
    return 1 if (table["psi"] > MAJOR).any() else 0


if __name__ == "__main__":
    sys.exit(main())
