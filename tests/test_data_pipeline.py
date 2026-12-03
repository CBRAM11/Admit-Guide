"""Tests for the College Scorecard pipeline, run on small hand-made fixture files."""

import pandas as pd
import pytest

from admit_guide.data import scorecard
from admit_guide.data.build import build
from admit_guide.data.programs import area_for
from admit_guide.data.requirements import GRE_RANGE

NULL = "NULL"


def _institution(unitid, name, **overrides):
    row = {
        "UNITID": unitid,
        "INSTNM": name,
        "CITY": "Town",
        "STABBR": "FL",
        "INSTURL": "example.edu",
        "CONTROL": 1,
        "CCBASIC": 15,
        "HIGHDEG": 4,
        "MAIN": 1,
        "CURROPER": 1,
        "ADM_RATE": 0.5,
        "SAT_AVG": 1300,
        "UGDS": 20000,
        "TUITIONFEE_IN": 10000,
        "TUITIONFEE_OUT": 30000,
        "LATITUDE": 29.6,
        "LONGITUDE": -82.3,
        "EXTRA_COLUMN": "ignored",
    }
    row.update(overrides)
    return row


@pytest.fixture
def scorecard_files(tmp_path):
    institutions = pd.DataFrame(
        [
            _institution(1, "Selective University", ADM_RATE=0.05, SAT_AVG=1550),
            _institution(2, "Middle University", ADM_RATE=0.4, CCBASIC=16),
            _institution(3, "Open University", ADM_RATE=0.9, SAT_AVG=NULL, CONTROL=2),
            _institution(4, "For-Profit U", CONTROL=3),
            _institution(5, "Branch Campus", MAIN=0),
            _institution(6, "Closed College", CURROPER=0),
            _institution(7, "Liberal Arts College", CCBASIC=21),
            _institution(8, "No Admit Rate U", ADM_RATE=NULL),
        ]
    )
    fields = pd.DataFrame(
        [
            {
                "UNITID": 1,
                "CIPCODE": "1107",
                "CIPDESC": "Computer Science.",
                "CREDLEV": 5,
                "CREDDESC": "Master's Degree",
            },
            {
                "UNITID": 1,
                "CIPCODE": "1107",
                "CIPDESC": "Computer Science.",
                "CREDLEV": 6,
                "CREDDESC": "Doctoral Degree",
            },
            {
                "UNITID": 1,
                "CIPCODE": "3070",
                "CIPDESC": "Data Science.",
                "CREDLEV": 5,
                "CREDDESC": "Master's Degree",
            },
            {
                "UNITID": 1,
                "CIPCODE": "1107",
                "CIPDESC": "Computer Science.",
                "CREDLEV": 3,
                "CREDDESC": "Bachelor's Degree",
            },
            {
                "UNITID": 2,
                "CIPCODE": "1410",
                "CIPDESC": "Electrical Engineering.",
                "CREDLEV": 5,
                "CREDDESC": "Master's Degree",
            },
            {
                "UNITID": 4,
                "CIPCODE": "5202",
                "CIPDESC": "Business Administration.",
                "CREDLEV": 5,
                "CREDDESC": "Master's Degree",
            },
        ]
    )
    inst_path, fos_path = tmp_path / "inst.csv", tmp_path / "fos.csv"
    institutions.to_csv(inst_path, index=False)
    fields.to_csv(fos_path, index=False)
    return inst_path, fos_path, tmp_path / "no_overrides.csv"


def test_filter_keeps_only_operating_graduate_research_universities(scorecard_files):
    unis, _ = build(*scorecard_files)
    assert sorted(unis["name"]) == ["Middle University", "Open University", "Selective University"]


def test_programs_are_graduate_level_at_selected_schools(scorecard_files):
    _, programs = build(*scorecard_files)
    assert set(programs["credential_level"]) <= {5, 6, 8}
    assert set(programs["unitid"]) == {1, 2}
    assert programs["cip_description"].str.endswith(".").sum() == 0


def test_more_selective_schools_get_higher_estimated_requirements(scorecard_files):
    unis, _ = build(*scorecard_files)
    by_name = unis.set_index("name")
    assert (
        by_name.loc["Selective University", "typical_gre"]
        > by_name.loc["Open University", "typical_gre"]
    )
    assert (
        by_name.loc["Selective University", "min_gpa"] >= by_name.loc["Open University", "min_gpa"]
    )
    assert unis["typical_gre"].between(*GRE_RANGE).all()
    assert (unis["requirements_source"] == "estimated").all()


def test_checked_requirements_override_estimates(scorecard_files, tmp_path):
    inst, fos, _ = scorecard_files
    overrides = tmp_path / "overrides.csv"
    overrides.write_text(
        "unitid,typical_gre,min_toefl,min_ielts,min_gpa,source_url,checked_on\n"
        "2,312,,6.5,3.2,https://example.edu/grad,2026-12-01\n"
    )
    unis, _ = build(inst, fos, overrides)
    row = unis.set_index("unitid").loc[2]
    assert row["typical_gre"] == 312 and row["min_gpa"] == 3.2
    assert row["requirements_source"] == "checked"
    assert row["min_toefl"] > 0  # blank cell keeps the estimate


def test_program_counts(scorecard_files):
    unis, _ = build(*scorecard_files)
    row = unis.set_index("unitid").loc[1]
    assert row["n_grad_programs"] == 2
    assert row["n_doctoral_programs"] == 1
    assert unis.set_index("unitid").loc[3, "n_grad_programs"] == 0


@pytest.mark.parametrize(
    ("cip", "area"),
    [
        ("3070", "Data Science"),
        ("1107", "Computer Science"),
        ("1419", "Mechanical Engineering"),
        ("1499", "Engineering"),
        ("9999", "Other"),
    ],
)
def test_area_mapping(cip, area):
    assert area_for(cip) == area


def test_find_download_links():
    html = (
        '<a href="https://x.gov/Most-Recent-Cohorts-Institution_05192025.zip">i</a>'
        '<a href="https://x.gov/Most-Recent-Cohorts-Field-of-Study_05192025.zip">f</a>'
    )
    links = scorecard.find_download_links(html)
    assert links["institution"].endswith("Institution_05192025.zip")
    assert links["field_of_study"].endswith("Field-of-Study_05192025.zip")


def test_find_download_links_errors_when_missing():
    with pytest.raises(RuntimeError):
        scorecard.find_download_links("<a href='other.zip'>x</a>")
