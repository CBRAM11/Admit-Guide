"""Smoke tests for the prototype app. They pin current behaviour before the model rework."""

import pytest

app = pytest.importorskip("admit_guide.app")


def test_dataset_loads_with_expected_shape():
    assert len(app.df) == 10
    assert set(app.required_columns) <= set(app.df.columns)


def test_unknown_university_is_reported():
    html = app.predict_admission_student(320, 100, 7, 3.5, "Nowhere University", "")
    assert "not found" in html


def test_prediction_returns_probability():
    html = app.predict_admission_student(330, 110, 8, 3.9, "University of Florida", "")
    assert "Final Admission Probability" in html


def test_program_search_finds_matches():
    html = app.search_programs("data science")
    assert "<table" in html


def test_empty_search_is_rejected():
    assert "Please enter" in app.search_programs("   ")
