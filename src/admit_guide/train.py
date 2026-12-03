"""Train, compare and calibrate admission models on simulated applications.

Evaluation is on universities AND applicants that training never saw. Every model is also
compared against the simulator's true probabilities, the best any model could do.

Usage:
    uv run python -m admit_guide.train            # full run, logs to MLflow
    uv run python -m admit_guide.train --trials 5 --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from admit_guide.features import CATEGORICAL, FEATURES, NUMERIC, build_features
from admit_guide.simulate import PROCESSED, SimulationConfig, simulate

REPO_ROOT = Path(__file__).resolve().parents[2]
SIMULATED = REPO_ROOT / "data" / "simulated" / "applications.csv.gz"
MODEL_DIR = REPO_ROOT / "models"
REPORT_DIR = REPO_ROOT / "reports"
SEED = 42

CENSUS_REGION = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(
        ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"
    ),
    **dict.fromkeys(
        [
            "DE",
            "DC",
            "FL",
            "GA",
            "MD",
            "NC",
            "SC",
            "VA",
            "WV",
            "AL",
            "KY",
            "MS",
            "TN",
            "AR",
            "LA",
            "OK",
            "TX",
        ],
        "South",
    ),
    **dict.fromkeys(
        ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "West"
    ),
    "PR": "Territories",
}


# --------------------------------------------------------------------------- data


@dataclass
class Split:
    X_fit: pd.DataFrame
    y_fit: pd.Series
    groups_fit: np.ndarray
    X_cal: pd.DataFrame
    y_cal: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    test_meta: pd.DataFrame


def load_applications(path: Path = SIMULATED) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    universities = pd.read_csv(PROCESSED / "universities.csv")
    programs = pd.read_csv(PROCESSED / "programs.csv", dtype={"cipcode": str})
    return simulate(universities, programs, SimulationConfig())


def make_split(apps: pd.DataFrame, universities: pd.DataFrame, seed: int = SEED) -> Split:
    """Hold out 20% of schools and 20% of applicants for test; 15% of the rest for calibration.

    Test rows are applications from held-out applicants to held-out schools, so neither the
    applicant nor the school was seen in training. Calibration rows come from schools not
    used to fit the model.
    """
    rng = np.random.default_rng(seed)
    schools = apps["unitid"].unique()
    people = apps["applicant_id"].unique()
    test_schools = set(rng.choice(schools, size=int(0.2 * len(schools)), replace=False))
    test_people = set(rng.choice(people, size=int(0.2 * len(people)), replace=False))
    rest_schools = [s for s in schools if s not in test_schools]
    cal_schools = set(rng.choice(rest_schools, size=int(0.15 * len(rest_schools)), replace=False))

    in_test_school = apps["unitid"].isin(test_schools)
    in_test_person = apps["applicant_id"].isin(test_people)
    test = apps[in_test_school & in_test_person]
    train = apps[~in_test_school & ~in_test_person]
    cal = train[train["unitid"].isin(cal_schools)]
    fit = train[~train["unitid"].isin(cal_schools)]

    X = {
        name: build_features(df, universities)
        for name, df in [("fit", fit), ("cal", cal), ("test", test)]
    }
    meta = test[["unitid", "applicant_id", "field", "is_international", "true_admit_prob"]].merge(
        universities[["unitid", "control", "research_class", "state"]], on="unitid", how="left"
    )
    meta["region"] = meta["state"].map(CENSUS_REGION).fillna("Other")
    return Split(
        X["fit"],
        fit["admitted"],
        fit["unitid"].to_numpy(),
        X["cal"],
        cal["admitted"],
        X["test"],
        test["admitted"].reset_index(drop=True),
        meta.reset_index(drop=True),
    )


# --------------------------------------------------------------------------- models


def rule_baseline(X: pd.DataFrame) -> np.ndarray:
    """The original prototype's logic: share of requirements met, blended with difficulty."""
    met = (
        (X["gre_gap"] >= 0).astype(int)
        + (X["gpa_gap"] >= 0).astype(int)
        + (X["toefl_short"] <= 0).astype(int)
    )
    return 0.7 * met / 3 + 0.3 * (1 - X["selectivity"])


def _tabular_preprocessor(scale: bool) -> ColumnTransformer:
    numeric = [("impute", SimpleImputer(strategy="constant", fill_value=0))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def logistic_model() -> Pipeline:
    return Pipeline(
        [("prep", _tabular_preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000))]
    )


def random_forest_model() -> Pipeline:
    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=SEED
    )
    return Pipeline([("prep", _tabular_preprocessor(scale=False)), ("clf", clf)])


def lightgbm_model(**params) -> lgb.LGBMClassifier:
    base = {"objective": "binary", "random_state": SEED, "verbose": -1, "n_jobs": -1}
    return lgb.LGBMClassifier(**{**base, **params})


def tune_lightgbm(split: Split, trials: int) -> dict:
    """Optuna search over LightGBM, scored by grouped (by school) cross-validated log loss."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = list(GroupKFold(n_splits=4).split(split.X_fit, split.y_fit, split.groups_fit))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 96, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        losses = []
        for train_idx, valid_idx in folds:
            model = lightgbm_model(**params).fit(
                split.X_fit.iloc[train_idx], split.y_fit.iloc[train_idx]
            )
            p = model.predict_proba(split.X_fit.iloc[valid_idx])[:, 1]
            losses.append(log_loss(split.y_fit.iloc[valid_idx], p))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return {**study.best_params, "subsample_freq": 1, "cv_log_loss": study.best_value}


# --------------------------------------------------------------------------- evaluation


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def score(y: pd.Series, p: np.ndarray, oracle: np.ndarray | None = None) -> dict:
    y_arr = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out = {
        "roc_auc": roc_auc_score(y_arr, p),
        "pr_auc": average_precision_score(y_arr, p),
        "brier": brier_score_loss(y_arr, p),
        "log_loss": log_loss(y_arr, p),
        "ece": expected_calibration_error(y_arr, p),
    }
    if oracle is not None:
        out["mae_vs_true_prob"] = float(np.mean(np.abs(p - oracle)))
    return {k: round(float(v), 4) for k, v in out.items()}


def fairness_table(split: Split, p: np.ndarray) -> pd.DataFrame:
    """Per-group ROC-AUC, Brier score, mean predicted vs actual admit rate."""
    from fairlearn.metrics import MetricFrame

    y = split.y_test.to_numpy()
    meta = split.test_meta.assign(
        is_international=split.test_meta["is_international"].map(
            {True: "International", False: "Domestic"}
        )
    )
    rows = []
    for attr in ["control", "research_class", "region", "is_international"]:
        frame = MetricFrame(
            metrics={
                "roc_auc": roc_auc_score,
                "brier": brier_score_loss,
                "actual_rate": lambda yt, yp: float(np.mean(yt)),
                "predicted_rate": lambda yt, yp: float(np.mean(yp)),
            },
            y_true=y,
            y_pred=p,
            sensitive_features=meta[attr],
        )
        table = frame.by_group.reset_index().rename(columns={attr: "group"})
        table["count"] = meta[attr].value_counts().reindex(table["group"]).to_numpy()
        table.insert(0, "attribute", attr)
        rows.append(table)
    return pd.concat(rows, ignore_index=True).round(4)


# --------------------------------------------------------------------------- reporting


def save_figures(split: Split, lgbm, probs: dict[str, np.ndarray], out_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from sklearn.calibration import calibration_curve

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
    for name in ["LightGBM (raw)", "LightGBM (calibrated)", "Logistic regression"]:
        frac, mean = calibration_curve(split.y_test, probs[name], n_bins=10)
        ax.plot(mean, frac, marker="o", lw=1.5, label=name)
    ax.set(
        xlabel="Predicted admit probability",
        ylabel="Observed admit rate",
        title="Calibration on held-out schools and applicants",
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    paths["calibration"] = out_dir / "calibration.png"
    fig.savefig(paths["calibration"], dpi=150)
    plt.close(fig)

    sample = split.X_test.sample(n=min(3000, len(split.X_test)), random_state=SEED)
    explainer = shap.TreeExplainer(lgbm)
    values = explainer(sample)
    plt.figure()
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.title("SHAP: what drives the LightGBM prediction")
    plt.tight_layout()
    paths["shap"] = out_dir / "shap_summary.png"
    plt.savefig(paths["shap"], dpi=150, bbox_inches="tight")
    plt.close("all")
    return paths


def model_card(metrics: dict, fairness: pd.DataFrame, params: dict, sizes: dict) -> str:
    table = pd.DataFrame(metrics).T[
        ["roc_auc", "pr_auc", "brier", "log_loss", "ece", "mae_vs_true_prob"]
    ]
    fair = fairness[
        ["attribute", "group", "count", "roc_auc", "brier", "actual_rate", "predicted_rate"]
    ]
    rounded = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in params.items()}
    best = metrics["LightGBM (calibrated)"]
    ceiling = metrics["Simulator truth (ceiling)"]
    return f"""# Model card: Admit-Guide admission model

Generated by `uv run python -m admit_guide.train`. Numbers below are from that run.

## What it predicts

The probability that an applicant with a given profile is admitted to a given graduate
program area at one of 270 US research universities. Trained on **simulated** applications
(see `DATA_CARD.md`). It learns the simulator's rules, not real admissions decisions.

## Model

LightGBM gradient-boosted trees, tuned with Optuna on 4-fold cross-validation grouped by
university, then calibrated with Platt (sigmoid) scaling on universities held out from fitting.
University name and ID are not features.

Best parameters: `{json.dumps(rounded)}`

## Evaluation

Test set: {sizes["test"]:,} applications from applicants **and** universities that were not
used in training or calibration (trained on {sizes["fit"]:,}, calibrated on {sizes["cal"]:,}).

{table.to_markdown()}

The calibrated LightGBM reaches ROC-AUC {best["roc_auc"]} against a ceiling of
{ceiling["roc_auc"]} (the simulator's true probabilities, which no model can beat), with an
expected calibration error of {best["ece"]}. Its predictions are on average
{best["mae_vs_true_prob"]} away from the true probability.

## Behaviour across groups

{fair.to_markdown(index=False)}

Groups here are school type, research class, Census region and applicant residency. Applicant
demographics (gender, race, income) are not simulated, so this is not a fairness audit of
real people.

## Explanations

`reports/figures/shap_summary.png` shows SHAP values on held-out rows. The app (next
step of the roadmap) will show a per-prediction SHAP breakdown.

## Limitations

- Simulated outcomes. Real admissions weigh essays, interviews, funding and fit in ways no
  public data shows.
- Graduate requirements are mostly estimated (see the data card).
- Self-rated inputs (statement and letter strength) are subjective.

## Intended use

Exploring which schools are a reach, a target or a safer choice, and which factors matter.
Not a guarantee of admission and not for making decisions about applicants.
"""


# --------------------------------------------------------------------------- main


def run(
    trials: int = 25, use_mlflow: bool = True, seed: int = SEED, calibration: str = "sigmoid"
) -> dict:
    universities = pd.read_csv(PROCESSED / "universities.csv")
    apps = load_applications()
    split = make_split(apps, universities, seed)
    oracle = split.test_meta["true_admit_prob"].to_numpy()

    probs: dict[str, np.ndarray] = {}
    probs["Prototype rule"] = rule_baseline(split.X_test).to_numpy()
    probs["Logistic regression"] = (
        logistic_model().fit(split.X_fit, split.y_fit).predict_proba(split.X_test)[:, 1]
    )
    probs["Random forest"] = (
        random_forest_model().fit(split.X_fit, split.y_fit).predict_proba(split.X_test)[:, 1]
    )

    params = tune_lightgbm(split, trials)
    lgb_params = {k: v for k, v in params.items() if k != "cv_log_loss"}
    lgbm = lightgbm_model(**lgb_params).fit(split.X_fit, split.y_fit)
    probs["LightGBM (raw)"] = lgbm.predict_proba(split.X_test)[:, 1]
    calibrated = CalibratedClassifierCV(FrozenEstimator(lgbm), method=calibration)
    calibrated.fit(split.X_cal, split.y_cal)
    probs["LightGBM (calibrated)"] = calibrated.predict_proba(split.X_test)[:, 1]
    probs["Simulator truth (ceiling)"] = oracle

    metrics = {name: score(split.y_test, p, oracle) for name, p in probs.items()}
    fairness = fairness_table(split, probs["LightGBM (calibrated)"])
    sizes = {"fit": len(split.X_fit), "cal": len(split.X_cal), "test": len(split.X_test)}

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    bundle = {"model": calibrated, "lgbm": lgbm, "features": FEATURES, "params": lgb_params}
    joblib.dump(bundle, MODEL_DIR / "admit_model.joblib", compress=3)
    figures = save_figures(split, lgbm, probs, REPORT_DIR / "figures")
    results = {"metrics": metrics, "params": params, "sizes": sizes}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    fairness.to_csv(REPORT_DIR / "fairness.csv", index=False)
    (REPORT_DIR / "model_card.md").write_text(model_card(metrics, fairness, lgb_params, sizes))

    if use_mlflow:
        _log_mlflow(results, figures)
    return results


def _log_mlflow(results: dict, figures: dict) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    )
    mlflow.set_experiment("admit-guide")
    with mlflow.start_run(run_name="lightgbm-calibrated"):
        mlflow.log_params({f"lgbm_{k}": v for k, v in results["params"].items()})
        mlflow.log_params({f"n_{k}": v for k, v in results["sizes"].items()})
        for model, values in results["metrics"].items():
            slug = model.lower().replace(" ", "_").replace("(", "").replace(")", "")
            mlflow.log_metrics({f"{slug}.{k}": v for k, v in values.items()})
        for path in figures.values():
            mlflow.log_artifact(str(path), artifact_path="figures")
        for name in ["metrics.json", "model_card.md", "fairness.csv"]:
            mlflow.log_artifact(str(REPORT_DIR / name))
        mlflow.log_artifact(str(MODEL_DIR / "admit_model.joblib"), artifact_path="model")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=25, help="Optuna trials for LightGBM")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    results = run(trials=args.trials, use_mlflow=not args.no_mlflow)
    print(pd.DataFrame(results["metrics"]).T.to_string())


if __name__ == "__main__":
    main()
