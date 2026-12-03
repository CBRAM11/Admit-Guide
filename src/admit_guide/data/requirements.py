"""Typical graduate admission requirements per university.

College Scorecard has no graduate test-score data, so requirements come from two places:

1. ``data/reference/grad_requirements.csv``: values a person checked on a program's own
   admissions page, with the page URL and the date checked. These win.
2. An estimate from selectivity for every other school. The estimate is a documented
   heuristic, not a measurement, and is flagged ``requirements_source = "estimated"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIREMENT_COLUMNS = ["typical_gre", "min_toefl", "min_ielts", "min_gpa"]

# Ranges the estimate maps selectivity onto: (least selective, most selective).
GRE_RANGE = (300, 330)  # GRE total (verbal + quant)
TOEFL_RANGE = (79, 105)  # TOEFL iBT
IELTS_RANGE = (6.0, 7.5)
GPA_RANGE = (3.0, 3.6)  # on a 4.0 scale


def selectivity_score(universities: pd.DataFrame) -> pd.Series:
    """A 0-1 selectivity score from admission rate, SAT average and research class.

    Each component is converted to a percentile rank among the selected schools, so the
    score is relative to this set of universities, not an absolute measure.
    """
    admit = 1 - universities["admission_rate"].rank(pct=True)
    sat = universities["sat_avg"].rank(pct=True).fillna(admit)
    r1 = (universities["research_class"] == "R1").astype(float)
    composite = 0.5 * admit + 0.35 * sat + 0.15 * r1
    return composite.rank(pct=True).round(4)


def _scale(score: pd.Series, low: float, high: float) -> pd.Series:
    return low + score * (high - low)


def estimate_requirements(universities: pd.DataFrame) -> pd.DataFrame:
    """Estimate typical requirements from the selectivity score."""
    s = universities["selectivity"]
    return pd.DataFrame(
        {
            "typical_gre": np.round(_scale(s, *GRE_RANGE)).astype(int),
            "min_toefl": np.round(_scale(s, *TOEFL_RANGE)).astype(int),
            "min_ielts": (np.round(_scale(s, *IELTS_RANGE) * 2) / 2),
            "min_gpa": np.round(_scale(s, *GPA_RANGE), 1),
        },
        index=universities.index,
    )


def load_overrides(path: Path) -> pd.DataFrame:
    """Read checked requirement values; an absent file means no overrides."""
    if not path.exists():
        return pd.DataFrame(columns=["unitid", *REQUIREMENT_COLUMNS, "source_url", "checked_on"])
    return pd.read_csv(path, comment="#")


def attach_requirements(universities: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Add requirement columns: checked values where available, estimates elsewhere."""
    out = universities.copy()
    out[REQUIREMENT_COLUMNS] = estimate_requirements(out)
    out["requirements_source"] = "estimated"
    if not overrides.empty:
        checked = overrides.set_index("unitid")
        hit = out["unitid"].isin(checked.index)
        for col in REQUIREMENT_COLUMNS:
            values = out.loc[hit, "unitid"].map(checked[col])
            out.loc[hit, col] = values.fillna(out.loc[hit, col])
        out.loc[hit, "requirements_source"] = "checked"
    return out
