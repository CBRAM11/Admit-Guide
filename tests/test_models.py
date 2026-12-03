"""Tests for features, the evaluation split and the training helpers."""

import numpy as np
import pandas as pd
import pytest

from admit_guide.features import FEATURES, FIELDS, build_features
from admit_guide.simulate import PROCESSED, SimulationConfig, simulate
from admit_guide.train import (
    expected_calibration_error,
    lightgbm_model,
    logistic_model,
    make_split,
    rule_baseline,
    score,
    tune_lightgbm,
)


@pytest.fixture(scope="module")
def universities():
    return pd.read_csv(PROCESSED / "universities.csv")


@pytest.fixture(scope="module")
def apps(universities):
    programs = pd.read_csv(PROCESSED / "programs.csv", dtype={"cipcode": str})
    return simulate(universities, programs, SimulationConfig(applicants=1500, seed=11))


@pytest.fixture(scope="module")
def split(apps, universities):
    return make_split(apps, universities, seed=0)


def test_features_have_no_identifiers(apps, universities):
    X = build_features(apps.head(50), universities)
    assert list(X.columns) == FEATURES
    assert not {"unitid", "name", "applicant_id"} & set(X.columns)


def test_domestic_applicants_have_no_toefl_penalty(universities):
    row = {
        "gre": 320,
        "gpa": 3.6,
        "toefl": np.nan,
        "is_international": False,
        "research_pubs": 0,
        "research_months": 0,
        "work_years": 0,
        "sop_strength": 3,
        "lor_strength": 3,
        "undergrad_tier": 3,
        "field": FIELDS[0],
        "unitid": universities["unitid"].iloc[0],
    }
    X = build_features(pd.DataFrame([row]), universities)
    assert X["toefl_short"].iloc[0] == 0
    assert np.isnan(X["toefl"].iloc[0])


def test_unknown_university_raises(universities):
    row = {
        "gre": 320,
        "gpa": 3.6,
        "toefl": 100,
        "is_international": True,
        "research_pubs": 0,
        "research_months": 0,
        "work_years": 0,
        "sop_strength": 3,
        "lor_strength": 3,
        "undergrad_tier": 3,
        "field": FIELDS[0],
        "unitid": -1,
    }
    with pytest.raises(ValueError):
        build_features(pd.DataFrame([row]), universities)


def test_split_holds_out_schools_and_applicants(apps, universities, split):
    test_rows = split.test_meta
    fit_rows = apps.loc[split.X_fit.index]
    assert set(test_rows["unitid"]).isdisjoint(fit_rows["unitid"])
    assert set(test_rows["applicant_id"]).isdisjoint(fit_rows["applicant_id"])
    cal_rows = apps.loc[split.X_cal.index]
    assert set(cal_rows["unitid"]).isdisjoint(fit_rows["unitid"])


def test_score_and_ece():
    y = np.array([0, 0, 1, 1])
    perfect = score(y, np.array([0.01, 0.02, 0.98, 0.99]))
    assert perfect["roc_auc"] == 1.0
    assert expected_calibration_error(y, np.full(4, 0.5)) == 0.0


def test_models_beat_the_prototype_rule(split):
    rule = score(split.y_test, rule_baseline(split.X_test))
    logit = logistic_model().fit(split.X_fit, split.y_fit)
    lr = score(split.y_test, logit.predict_proba(split.X_test)[:, 1])
    gbm = lightgbm_model(n_estimators=100).fit(split.X_fit, split.y_fit)
    lg = score(split.y_test, gbm.predict_proba(split.X_test)[:, 1])
    assert lr["roc_auc"] > rule["roc_auc"]
    assert lg["roc_auc"] > rule["roc_auc"]


def test_tuning_returns_parameters(split):
    params = tune_lightgbm(split, trials=1)
    assert {"n_estimators", "learning_rate", "num_leaves", "cv_log_loss"} <= params.keys()
