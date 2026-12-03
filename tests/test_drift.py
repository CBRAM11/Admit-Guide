"""Tests for profile logging and the PSI drift report."""

import json

import numpy as np
import pandas as pd
import pytest

from admit_guide import drift
from admit_guide.service import Profile


def _profiles(n, rng, gre_mean=312, field="Computer Science"):
    return pd.DataFrame(
        {
            "gre": rng.normal(gre_mean, 9, n).round(),
            "gpa": rng.normal(3.35, 0.3, n).clip(2, 4),
            "research_pubs": rng.poisson(0.5, n),
            "research_months": rng.integers(0, 24, n),
            "work_years": rng.exponential(1.4, n).round(1),
            "sop_strength": rng.integers(1, 6, n),
            "lor_strength": rng.integers(1, 6, n),
            "undergrad_tier": rng.integers(1, 6, n),
            "field": field,
            "is_international": rng.random(n) < 0.5,
        }
    )


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    assert drift.psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_flags_a_shift():
    rng = np.random.default_rng(0)
    assert drift.psi(rng.normal(size=5000), rng.normal(1.0, 1, 5000)) > drift.MAJOR


def test_categorical_psi():
    same = drift.psi_categorical(["a", "b"] * 50, ["a", "b"] * 50)
    shifted = drift.psi_categorical(["a", "b"] * 50, ["a"] * 90 + ["b"] * 10)
    assert same < 1e-6 < drift.MODERATE < shifted


def test_compare_reports_the_shifted_feature():
    rng = np.random.default_rng(1)
    table = drift.compare(_profiles(3000, rng), _profiles(500, rng, gre_mean=325))
    by_feature = table.set_index("feature")
    assert by_feature.loc["gre", "status"] == "major shift"
    assert by_feature.loc["gpa", "status"] == "stable"


def test_log_profile_writes_jsonl(tmp_path, monkeypatch):
    log = tmp_path / "profiles.jsonl"
    monkeypatch.setenv("ADMIT_GUIDE_PROFILE_LOG", str(log))
    drift.log_profile(Profile(gre=330), "predict")
    row = json.loads(log.read_text().splitlines()[0])
    assert row["gre"] == 330 and row["source"] == "predict"
    assert "toefl" not in row and "ielts" not in row


def test_log_profile_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIT_GUIDE_PROFILE_LOG", "off")
    drift.log_profile(Profile(), "predict")  # must not raise or write


@pytest.mark.parametrize(("gre_mean", "code"), [(312, 0), (330, 1)])
def test_report_exit_code(tmp_path, monkeypatch, gre_mean, code):
    rng = np.random.default_rng(2)
    monkeypatch.setattr(drift, "reference_profiles", lambda: _profiles(3000, rng))
    live = _profiles(300, rng, gre_mean=gre_mean).assign(at="2026-12-03T12:00:00+00:00")
    log = tmp_path / "profiles.jsonl"
    live.to_json(log, orient="records", lines=True)
    out = tmp_path / "report.md"
    assert drift.main(["--log", str(log), "--out", str(out)]) == code
    assert "Input drift report" in out.read_text()
