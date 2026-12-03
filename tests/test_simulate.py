"""Tests for the applicant simulator, run on the committed university data."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from admit_guide.simulate import (
    PROCESSED,
    SimulationConfig,
    calibrate_intercepts,
    simulate,
    summarize,
    target_admit_rate,
)


@pytest.fixture(scope="module")
def data():
    unis = pd.read_csv(PROCESSED / "universities.csv")
    programs = pd.read_csv(PROCESSED / "programs.csv", dtype={"cipcode": str})
    return unis, programs


@pytest.fixture(scope="module")
def sim(data):
    cfg = SimulationConfig(applicants=4000, seed=7)
    return cfg, simulate(*data, cfg)


def test_same_seed_gives_same_data(data):
    cfg = SimulationConfig(applicants=300, seed=1)
    pd.testing.assert_frame_equal(simulate(*data, cfg), simulate(*data, cfg))


def test_different_seed_gives_different_data(data):
    a = simulate(*data, SimulationConfig(applicants=300, seed=1))
    b = simulate(*data, SimulationConfig(applicants=300, seed=2))
    assert not a["admitted"].equals(b["admitted"]) or not a["gre"].equals(b["gre"])


def test_school_admit_rates_match_targets(data, sim):
    unis, _ = data
    cfg, apps = sim
    probs = apps.groupby("unitid")["true_admit_prob"].mean()
    target = target_admit_rate(unis, cfg).set_axis(unis["unitid"]).reindex(probs.index)
    # Calibration is exact on the true probabilities, up to solver tolerance.
    assert np.allclose(probs, target, atol=1e-6)
    summary = summarize(apps, unis, cfg)
    assert summary["applicants"] == 4000


def test_applicants_only_apply_where_their_field_is_offered(data, sim):
    _, programs = data
    _, apps = sim
    offered = set(zip(programs["unitid"], programs["area"], strict=True))
    pairs = set(zip(apps["unitid"], apps["field"], strict=True))
    assert pairs <= offered


def test_no_duplicate_applications(sim):
    _, apps = sim
    assert not apps.duplicated(["applicant_id", "unitid"]).any()


def test_hidden_factors_keep_outcomes_uncertain(sim):
    _, apps = sim
    middle = apps["true_admit_prob"].between(0.2, 0.8).mean()
    assert middle > 0.2  # a real share of applications are genuinely uncertain


def test_stronger_profile_raises_admit_probability(data):
    """With the hidden noise off, a higher GRE strictly raises the true probability."""
    unis, programs = data
    cfg = replace(SimulationConfig(applicants=2000, seed=3), hidden_noise_sd=0.0)
    apps = simulate(unis, programs, cfg)
    one_school = apps[apps["unitid"] == apps["unitid"].value_counts().index[0]]
    corr = np.corrcoef(one_school["gre"], one_school["true_admit_prob"])[0, 1]
    assert corr > 0.2


def test_calibrate_intercepts_hits_target():
    scores = np.random.default_rng(0).normal(size=500)
    groups = np.repeat([1, 2], 250)
    intercepts = calibrate_intercepts(scores, groups, {1: 0.1, 2: 0.6})
    assert abs(expit(intercepts[1] + scores[:250]).mean() - 0.1) < 1e-6
    assert abs(expit(intercepts[2] + scores[250:]).mean() - 0.6) < 1e-6
