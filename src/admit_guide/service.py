"""Prediction service used by the API and the UI.

Loads the university table, the program table and the trained model once, then answers:

* ``predict``: admit chance at one school, with the factors that moved it (SHAP);
* ``recommend``: admit chance at every school offering the applicant's field, bucketed into
  reach, target and safer choices;
* ``search_programs``: free-text search over graduate programs.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from admit_guide.drift import log_profile
from admit_guide.features import FIELDS, build_features

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = Path(os.environ.get("ADMIT_GUIDE_PROCESSED", REPO_ROOT / "data" / "processed"))
MODEL_PATH = Path(os.environ.get("ADMIT_GUIDE_MODEL", REPO_ROOT / "models" / "admit_model.joblib"))

REACH_BELOW = 0.25
SAFE_ABOVE = 0.60

# ETS published IELTS-to-TOEFL iBT comparison, midpoint of each band.
IELTS_TO_TOEFL = {
    9.0: 119,
    8.5: 116,
    8.0: 112,
    7.5: 106,
    7.0: 98,
    6.5: 86,
    6.0: 69,
    5.5: 53,
    5.0: 40,
}

FACTOR_LABELS = {
    "gre": "GRE score",
    "gre_gap": "GRE vs school's typical score",
    "gpa": "GPA",
    "gpa_gap": "GPA vs school's floor",
    "toefl": "TOEFL score",
    "toefl_short": "TOEFL below school's minimum",
    "research_pubs": "Publications",
    "research_months": "Research experience",
    "work_years": "Work experience",
    "sop_strength": "Statement of purpose",
    "lor_strength": "Recommendation letters",
    "undergrad_tier": "Undergraduate institution",
    "selectivity": "School selectivity",
    "admission_rate": "School admission rate",
    "typical_gre": "School's typical GRE",
    "min_gpa": "School's GPA floor",
    "min_toefl": "School's TOEFL minimum",
    "n_grad_programs": "School size (programs)",
    "is_international": "International applicant",
    "is_r1": "R1 research university",
    "is_public": "Public university",
    "field": "Field of study",
}


@dataclass
class Profile:
    gre: int = 315
    gpa: float = 3.5
    field: str = "Computer Science"
    is_international: bool = False
    toefl: float | None = None
    ielts: float | None = None
    research_pubs: int = 0
    research_months: int = 0
    work_years: float = 0.0
    sop_strength: int = 3
    lor_strength: int = 3
    undergrad_tier: int = 3

    def english_score(self) -> float | None:
        """TOEFL equivalent; IELTS is converted with the ETS comparison table."""
        if not self.is_international:
            return None
        if self.toefl is not None:
            return float(self.toefl)
        if self.ielts is not None:
            band = min(IELTS_TO_TOEFL, key=lambda b: abs(b - self.ielts))
            return float(IELTS_TO_TOEFL[band])
        return None

    def validate(self) -> None:
        if self.field not in FIELDS:
            raise ValueError(f"Unknown field {self.field!r}. Choose one of: {', '.join(FIELDS)}")
        if self.is_international and self.english_score() is None:
            raise ValueError("International applicants need a TOEFL or IELTS score")


def bucket(prob: float) -> str:
    if prob < REACH_BELOW:
        return "Reach"
    if prob > SAFE_ABOVE:
        return "Safer"
    return "Target"


class AdmitService:
    def __init__(self, processed: Path = PROCESSED, model_path: Path = MODEL_PATH):
        self.universities = pd.read_csv(processed / "universities.csv")
        self.programs = pd.read_csv(processed / "programs.csv", dtype={"cipcode": str})
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.lgbm = bundle["lgbm"]
        self._by_id = self.universities.set_index("unitid")
        self._offers = self.programs.groupby("area")["unitid"].unique().map(set).to_dict()

    # ------------------------------------------------------------------ helpers

    def _pairs(self, profile: Profile, unitids) -> pd.DataFrame:
        p = asdict(profile)
        p["toefl"] = profile.english_score()
        p.pop("ielts")
        rows = pd.DataFrame([p] * len(unitids))
        rows["unitid"] = list(unitids)
        return rows

    def school_options(self) -> list[tuple[str, int]]:
        df = self.universities.sort_values("name")
        return list(zip(df["name"] + " (" + df["state"] + ")", df["unitid"], strict=True))

    def schools_offering(self, field: str) -> list[int]:
        return sorted(self._offers.get(field, set()))

    @cached_property
    def _explainer(self):
        import shap

        return shap.TreeExplainer(self.lgbm)

    # ------------------------------------------------------------------ queries

    def predict(self, profile: Profile, unitid: int, top: int = 6) -> dict:
        profile.validate()
        if unitid not in self._by_id.index:
            raise KeyError(f"Unknown university id {unitid}")
        log_profile(profile, "predict")
        X = build_features(self._pairs(profile, [unitid]), self.universities)
        prob = float(self.model.predict_proba(X)[0, 1])
        contributions = self._explainer(X).values[0]
        factors = (
            pd.DataFrame({"feature": X.columns, "impact": contributions})
            .assign(factor=lambda d: d["feature"].map(FACTOR_LABELS))
            .reindex(columns=["factor", "impact"])
        )
        if not profile.is_international:  # English-test factors don't apply
            factors = factors[~X.columns.isin(["toefl", "toefl_short", "min_toefl"])]
        factors = factors.loc[factors["impact"].abs().sort_values(ascending=False).index].head(top)
        school = self._by_id.loc[unitid]
        offers_field = unitid in self._offers.get(profile.field, set())
        return {
            "unitid": int(unitid),
            "university": school["name"],
            "state": school["state"],
            "admit_probability": round(prob, 4),
            "category": bucket(prob),
            "offers_field": bool(offers_field),
            "requirements": {
                "typical_gre": int(school["typical_gre"]),
                "min_gpa": float(school["min_gpa"]),
                "min_toefl": int(school["min_toefl"]),
                "min_ielts": float(school["min_ielts"]),
                "source": school["requirements_source"],
            },
            # Log-odds contributions of the uncalibrated model. Calibration is monotone, so
            # the direction and ranking of factors carry over to the final probability.
            "factors": [
                {"factor": r.factor, "impact": round(float(r.impact), 3)}
                for r in factors.itertuples()
            ],
        }

    def recommend(
        self,
        profile: Profile,
        states: list[str] | None = None,
        control: str | None = None,
        max_tuition: float | None = None,
    ) -> pd.DataFrame:
        profile.validate()
        log_profile(profile, "recommend")
        ids = self.schools_offering(profile.field)
        schools = self._by_id.loc[ids].reset_index()
        if states:
            schools = schools[schools["state"].isin(states)]
        if control:
            schools = schools[schools["control"] == control]
        if max_tuition is not None:
            schools = schools[schools["tuition_out_of_state"].fillna(0) <= max_tuition]
        if schools.empty:
            return pd.DataFrame(
                columns=["university", "state", "control", "admit_probability", "category"]
            )
        X = build_features(self._pairs(profile, schools["unitid"]), self.universities)
        schools = schools.assign(admit_probability=self.model.predict_proba(X)[:, 1].round(4))
        schools["category"] = schools["admit_probability"].map(bucket)
        cols = [
            "unitid",
            "name",
            "state",
            "control",
            "research_class",
            "admit_probability",
            "category",
            "typical_gre",
            "min_gpa",
            "tuition_out_of_state",
        ]
        return (
            schools[cols]
            .rename(columns={"name": "university"})
            .sort_values("admit_probability")
            .reset_index(drop=True)
        )

    @cached_property
    def _program_index(self):
        docs = self.programs.merge(
            self.universities[["unitid", "name", "state", "city"]], on="unitid"
        )
        docs["text"] = (
            docs["cip_description"]
            + " "
            + docs["area"]
            + " "
            + docs["credential_description"].fillna("")
        )
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        return docs, vectorizer, vectorizer.fit_transform(docs["text"])

    def search_programs(self, query: str, profile: Profile | None = None, top: int = 20):
        if not query or not query.strip():
            raise ValueError("Enter a few words describing what you want to study")
        docs, vectorizer, matrix = self._program_index
        sims = linear_kernel(vectorizer.transform([query]), matrix).ravel()
        hits = docs.assign(score=sims.round(3))[sims > 0]
        if hits.empty:
            return pd.DataFrame(columns=["university", "program", "credential", "match"])
        best = (
            hits.sort_values("score", ascending=False)
            .groupby("unitid", as_index=False)
            .agg(
                university=("name", "first"),
                state=("state", "first"),
                program=("cip_description", "first"),
                credential=("credential_description", "first"),
                match=("score", "max"),
            )
            .sort_values("match", ascending=False)
            .head(top)
        )
        best["match"] = best["match"].round(3)
        if profile is not None:
            profile.validate()
            X = build_features(self._pairs(profile, best["unitid"]), self.universities)
            best["admit_probability"] = self.model.predict_proba(X)[:, 1].round(4)
            best["category"] = best["admit_probability"].map(bucket)
            # Among equally good matches, show the most attainable schools first.
            best = best.sort_values(["match", "admit_probability"], ascending=[False, False])
        return best.reset_index(drop=True)


_service: AdmitService | None = None


def get_service() -> AdmitService:
    global _service
    if _service is None:
        _service = AdmitService()
    return _service


def as_records(df: pd.DataFrame) -> list[dict]:
    return df.replace({np.nan: None}).to_dict(orient="records")
