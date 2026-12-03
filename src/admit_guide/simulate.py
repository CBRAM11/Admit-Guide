"""Seeded applicant simulator, calibrated to each university's real admission rate.

Real admissions decisions are not public, so Admit-Guide trains on simulated applications.
The simulation is written to be honest about what a model can learn:

* every rule lives in :class:`SimulationConfig` and this file, and the data card describes it;
* part of each decision depends on things no application form shows (``hidden_noise_sd``),
  so no model can reach perfect accuracy;
* each school's intercept is solved so its simulated admit rate matches its target rate;
* the true admit probability is saved as ``true_admit_prob`` so the model can be scored
  against the best possible predictions, not only against coin-flip outcomes.

Usage:
    uv run python -m admit_guide.simulate --applicants 20000 --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "data" / "simulated"

# Popular graduate fields applicants choose from, with their share of applicants.
FIELD_SHARES = {
    "Computer Science": 0.22,
    "Data Science": 0.08,
    "Business Analytics": 0.05,
    "Electrical Engineering": 0.08,
    "Mechanical Engineering": 0.06,
    "Civil Engineering": 0.04,
    "Engineering": 0.05,
    "Mathematics & Statistics": 0.05,
    "Business": 0.10,
    "Biological Sciences": 0.07,
    "Health": 0.07,
    "Physical Sciences": 0.05,
    "Psychology": 0.04,
    "Social Sciences": 0.04,
}

APPLICANT_FEATURES = [
    "gre",
    "gpa",
    "toefl",
    "is_international",
    "research_pubs",
    "research_months",
    "work_years",
    "sop_strength",
    "lor_strength",
    "undergrad_tier",
    "field",
]


@dataclass(frozen=True)
class SimulationConfig:
    applicants: int = 20_000
    seed: int = 42
    min_schools: int = 4
    max_schools: int = 12
    international_share: float = 0.5
    # How strongly each factor moves the log-odds of admission.
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "gre_gap": 0.8,  # per 10 GRE points above the school's typical score
            "gpa_gap": 1.0,  # per 0.25 GPA points above the school's floor
            "toefl_short": -1.5,  # per 5 TOEFL points below the school's minimum
            "gpa_below_floor": -2.0,  # flat penalty when GPA is 0.3+ below the floor
            "research_pubs": 0.45,
            "research_months": 0.03,
            "work_years": 0.12,  # capped at 5 years
            "sop_strength": 0.35,  # per point above 3 on a 1-5 scale
            "lor_strength": 0.4,
            "undergrad_tier": 0.3,
        }
    )
    hidden_noise_sd: float = 0.9  # interview, fit, timing: things the form never shows
    # Graduate programs usually admit a smaller share than the undergraduate rate Scorecard
    # reports, so targets are the undergraduate rate scaled down, then clipped.
    grad_rate_multiplier: float = 0.8
    target_rate_bounds: tuple[float, float] = (0.03, 0.75)


def target_admit_rate(universities: pd.DataFrame, cfg: SimulationConfig) -> pd.Series:
    """Each school's target graduate admit rate, derived from its Scorecard admission rate."""
    rate = universities["admission_rate"] * cfg.grad_rate_multiplier
    return rate.clip(*cfg.target_rate_bounds)


def generate_applicants(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.applicants
    ability = rng.normal(0, 1, n)  # shared latent ability makes scores correlate realistically

    gre = np.clip(np.round(312 + 9 * ability + rng.normal(0, 5, n)), 260, 340)
    gpa = np.clip(np.round(3.35 + 0.28 * ability + rng.normal(0, 0.18, n), 2), 2.0, 4.0)
    intl = rng.random(n) < cfg.international_share
    toefl = np.where(
        intl, np.clip(np.round(98 + 6 * ability + rng.normal(0, 7, n)), 60, 120), np.nan
    )
    research_pubs = rng.poisson(np.exp(-0.9 + 0.5 * ability))
    research_months = np.clip(np.round(rng.gamma(1.5, 6, n) * (rng.random(n) < 0.7)), 0, 48)
    work_years = np.clip(np.round(rng.exponential(1.4, n), 1), 0, 10)

    def rating(center):
        return np.clip(np.round(center + rng.normal(0, 0.9, n)), 1, 5).astype(int)

    sop = rating(3.1 + 0.3 * ability)
    lor = rating(3.1 + 0.4 * ability)
    tier = rating(3.0 + 0.6 * ability)
    fields = rng.choice(list(FIELD_SHARES), n, p=np.array(list(FIELD_SHARES.values())))

    return pd.DataFrame(
        {
            "applicant_id": np.arange(n),
            "gre": gre.astype(int),
            "gpa": gpa,
            "toefl": toefl,
            "is_international": intl,
            "research_pubs": research_pubs,
            "research_months": research_months.astype(int),
            "work_years": work_years,
            "sop_strength": sop,
            "lor_strength": lor,
            "undergrad_tier": tier,
            "field": fields,
            "_ability": ability,
        }
    )


def choose_schools(
    applicants: pd.DataFrame,
    universities: pd.DataFrame,
    offers: dict[str, np.ndarray],
    cfg: SimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Each applicant applies to schools offering their field, mostly near their own level."""
    sel = universities["selectivity"].to_numpy()
    own_level = pd.Series(applicants["_ability"]).rank(pct=True).to_numpy()
    rows_app, rows_uni = [], []
    for i, (level, fld) in enumerate(zip(own_level, applicants["field"], strict=True)):
        candidates = offers.get(fld)
        if candidates is None or len(candidates) == 0:
            continue
        aim = level + 0.1  # applicants aim slightly above their level
        spread = 0.18
        weights = np.exp(-((sel[candidates] - aim) ** 2) / (2 * spread**2)) + 1e-3
        k = min(rng.integers(cfg.min_schools, cfg.max_schools + 1), len(candidates))
        picked = rng.choice(candidates, size=k, replace=False, p=weights / weights.sum())
        rows_app.extend([i] * k)
        rows_uni.extend(picked)
    return pd.DataFrame({"applicant_idx": rows_app, "uni_idx": rows_uni})


def linear_score(apps: pd.DataFrame, cfg: SimulationConfig, rng: np.random.Generator):
    """Log-odds contribution of the applicant, before the school intercept."""
    w = cfg.weights
    toefl_short = np.where(
        apps["is_international"], np.maximum(0, apps["min_toefl"] - apps["toefl"]) / 5, 0
    )
    score = (
        w["gre_gap"] * (apps["gre"] - apps["typical_gre"]) / 10
        + w["gpa_gap"] * (apps["gpa"] - apps["min_gpa"]) / 0.25
        + w["toefl_short"] * toefl_short
        + w["gpa_below_floor"] * (apps["gpa"] < apps["min_gpa"] - 0.3)
        + w["research_pubs"] * apps["research_pubs"]
        + w["research_months"] * apps["research_months"]
        + w["work_years"] * np.minimum(apps["work_years"], 5)
        + w["sop_strength"] * (apps["sop_strength"] - 3)
        + w["lor_strength"] * (apps["lor_strength"] - 3)
        + w["undergrad_tier"] * (apps["undergrad_tier"] - 3)
    )
    return score.to_numpy() + rng.normal(0, cfg.hidden_noise_sd, len(apps))


def calibrate_intercepts(scores: np.ndarray, groups: np.ndarray, targets: dict) -> dict:
    """Solve each school's intercept so its mean admit probability equals its target."""
    intercepts = {}
    for g in np.unique(groups):
        s = scores[groups == g]
        t = targets[g]
        intercepts[g] = brentq(lambda a, s=s, t=t: expit(a + s).mean() - t, -40, 40)
    return intercepts


def simulate(universities: pd.DataFrame, programs: pd.DataFrame, cfg: SimulationConfig):
    """Return one row per (applicant, university) application with the admit outcome."""
    rng = np.random.default_rng(cfg.seed)
    unis = universities.reset_index(drop=True)
    pos = pd.Series(unis.index, index=unis["unitid"])
    offers = {
        area: pos[pos.index.isin(grp["unitid"].unique())].to_numpy()
        for area, grp in programs.groupby("area")
    }

    applicants = generate_applicants(cfg, rng)
    links = choose_schools(applicants, unis, offers, cfg, rng)

    apps = pd.concat(
        [
            applicants.iloc[links["applicant_idx"]].reset_index(drop=True),
            unis.iloc[links["uni_idx"]].reset_index(drop=True),
        ],
        axis=1,
    )
    scores = linear_score(apps, cfg, rng)
    targets = dict(zip(unis["unitid"], target_admit_rate(unis, cfg), strict=True))
    intercepts = calibrate_intercepts(scores, apps["unitid"].to_numpy(), targets)

    apps["true_admit_prob"] = expit(apps["unitid"].map(intercepts).to_numpy() + scores)
    apps["admitted"] = (rng.random(len(apps)) < apps["true_admit_prob"]).astype(int)
    keep = ["applicant_id", *APPLICANT_FEATURES[:-1], "field", "unitid", "name"]
    return apps[[*keep, "true_admit_prob", "admitted"]]


def summarize(apps: pd.DataFrame, universities: pd.DataFrame, cfg: SimulationConfig) -> dict:
    by_school = apps.groupby("unitid")["admitted"].agg(["mean", "size"])
    target = target_admit_rate(universities, cfg).set_axis(universities["unitid"])
    err = (by_school["mean"] - target.reindex(by_school.index)).abs()
    big = by_school["size"] >= 200
    return {
        "config": asdict(cfg),
        "applications": len(apps),
        "applicants": int(apps["applicant_id"].nunique()),
        "universities_with_applications": int(by_school.shape[0]),
        "overall_admit_rate": round(float(apps["admitted"].mean()), 4),
        "median_applications_per_school": int(by_school["size"].median()),
        "admit_rate_abs_error_schools_200plus": {
            "mean": round(float(err[big].mean()), 4),
            "max": round(float(err[big].max()), 4),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--applicants", type=int, default=SimulationConfig.applicants)
    parser.add_argument("--seed", type=int, default=SimulationConfig.seed)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    cfg = SimulationConfig(applicants=args.applicants, seed=args.seed)
    universities = pd.read_csv(PROCESSED / "universities.csv")
    programs = pd.read_csv(PROCESSED / "programs.csv", dtype={"cipcode": str})
    apps = simulate(universities, programs, cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    apps.to_csv(args.out / "applications.csv.gz", index=False)
    summary = summarize(apps, universities, cfg)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
