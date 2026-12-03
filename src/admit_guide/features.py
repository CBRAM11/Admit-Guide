"""Turn (applicant, university) pairs into model features.

The model never sees a university's name or ID, only its characteristics, so it can score
schools it was not trained on and cannot memorize names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from admit_guide.simulate import FIELD_SHARES

FIELDS = sorted(FIELD_SHARES)

APPLICANT_NUMERIC = [
    "gre",
    "gpa",
    "toefl",
    "research_pubs",
    "research_months",
    "work_years",
    "sop_strength",
    "lor_strength",
    "undergrad_tier",
]
SCHOOL_NUMERIC = [
    "selectivity",
    "admission_rate",
    "typical_gre",
    "min_gpa",
    "min_toefl",
    "n_grad_programs",
]
GAP_FEATURES = ["gre_gap", "gpa_gap", "toefl_short"]
BINARY = ["is_international", "is_r1", "is_public"]
CATEGORICAL = ["field"]

NUMERIC = APPLICANT_NUMERIC + SCHOOL_NUMERIC + GAP_FEATURES + BINARY
FEATURES = NUMERIC + CATEGORICAL

SCHOOL_COLUMNS = [
    "unitid",
    "selectivity",
    "admission_rate",
    "typical_gre",
    "min_gpa",
    "min_toefl",
    "n_grad_programs",
    "research_class",
    "control",
    "state",
]


def build_features(pairs: pd.DataFrame, universities: pd.DataFrame) -> pd.DataFrame:
    """Join school columns onto applicant rows and add gap features.

    ``pairs`` needs the applicant columns, ``field`` and ``unitid``. Domestic applicants
    leave ``toefl`` empty.
    """
    df = pairs.drop(columns=[c for c in SCHOOL_COLUMNS if c != "unitid"], errors="ignore")
    df = df.merge(universities[SCHOOL_COLUMNS], on="unitid", how="left", validate="m:1")
    df.index = pairs.index  # keep the caller's row labels
    if df["selectivity"].isna().any():
        raise ValueError("Some rows reference a university that is not in the table")

    intl = df["is_international"].astype(bool)
    toefl = pd.to_numeric(df["toefl"], errors="coerce")
    out = pd.DataFrame(index=df.index)
    for col in APPLICANT_NUMERIC + SCHOOL_NUMERIC:
        if col != "toefl":
            out[col] = df[col].astype(float)
    out["toefl"] = np.where(intl, toefl, np.nan)
    out["gre_gap"] = df["gre"] - df["typical_gre"]
    out["gpa_gap"] = df["gpa"] - df["min_gpa"]
    out["toefl_short"] = np.where(intl, np.maximum(0, df["min_toefl"] - toefl.fillna(0)), 0)
    out["is_international"] = intl.astype(int)
    out["is_r1"] = (df["research_class"] == "R1").astype(int)
    out["is_public"] = (df["control"] == "Public").astype(int)
    out["field"] = pd.Categorical(df["field"], categories=FIELDS)
    return out[FEATURES]
