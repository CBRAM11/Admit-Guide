"""Fetch and filter U.S. Department of Education College Scorecard data.

College Scorecard is public-domain federal data. We use two of its files:

* the institution-level "Most Recent Cohorts" file (one row per institution), and
* the field-of-study "Most Recent Cohorts" file (one row per institution x program x credential).

The download step is separate from the build step, so the build can also run on files
a person downloaded by hand from https://collegescorecard.ed.gov/data/.
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_PAGE = "https://collegescorecard.ed.gov/data/"
USER_AGENT = "admit-guide-data-pipeline"

INSTITUTION_PATTERN = re.compile(r"Most-Recent-Cohorts-Institution[^/]*\.(?:zip|csv)$", re.I)
FIELD_OF_STUDY_PATTERN = re.compile(r"Most-Recent-Cohorts-Field-of-Study[^/]*\.(?:zip|csv)$", re.I)

# Institution columns we keep. Names follow the Scorecard data dictionary.
INSTITUTION_COLUMNS = {
    "UNITID": "unitid",
    "INSTNM": "name",
    "CITY": "city",
    "STABBR": "state",
    "INSTURL": "url",
    "CONTROL": "control",
    "CCBASIC": "carnegie_basic",
    "HIGHDEG": "highest_degree",
    "MAIN": "main_campus",
    "CURROPER": "currently_operating",
    "ADM_RATE": "admission_rate",
    "SAT_AVG": "sat_avg",
    "UGDS": "undergrad_enrollment",
    "TUITIONFEE_IN": "tuition_in_state",
    "TUITIONFEE_OUT": "tuition_out_of_state",
    "LATITUDE": "latitude",
    "LONGITUDE": "longitude",
}

FIELD_OF_STUDY_COLUMNS = {
    "UNITID": "unitid",
    "CIPCODE": "cipcode",
    "CIPDESC": "cip_description",
    "CREDLEV": "credential_level",
    "CREDDESC": "credential_description",
}

# Carnegie basic classification (2021 edition, as published in Scorecard's CCBASIC).
CARNEGIE_R1 = 15  # Doctoral Universities: Very High Research Activity
CARNEGIE_R2 = 16  # Doctoral Universities: High Research Activity
RESEARCH_CLASSES = {CARNEGIE_R1: "R1", CARNEGIE_R2: "R2"}

CONTROL_LABELS = {1: "Public", 2: "Private nonprofit", 3: "Private for-profit"}
HIGHEST_DEGREE_GRADUATE = 4
GRAD_CREDENTIAL_LEVELS = {5: "Master's", 6: "Doctoral", 8: "Graduate certificate"}


def find_download_links(page_html: str) -> dict[str, str]:
    """Return the institution and field-of-study download URLs found on the data page."""
    links = re.findall(r'href="([^"]+)"', page_html)
    found: dict[str, str] = {}
    for link in links:
        if "institution" not in found and INSTITUTION_PATTERN.search(link):
            found["institution"] = link
        elif "field_of_study" not in found and FIELD_OF_STUDY_PATTERN.search(link):
            found["field_of_study"] = link
    missing = {"institution", "field_of_study"} - found.keys()
    if missing:
        raise RuntimeError(f"Could not find download links for: {sorted(missing)} on {DATA_PAGE}")
    return found


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def download(raw_dir: Path) -> dict[str, Path]:
    """Download both Scorecard files into ``raw_dir`` and return their CSV paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    links = find_download_links(_get(DATA_PAGE).decode("utf-8", errors="replace"))
    paths = {}
    for key, url in links.items():
        payload = _get(url)
        target = raw_dir / f"scorecard_{key}.csv"
        if url.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                csv_names = [
                    n
                    for n in archive.namelist()
                    if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
                ]
                target.write_bytes(archive.read(csv_names[0]))
        else:
            target.write_bytes(payload)
        paths[key] = target
    return paths


def load_institutions(path: Path) -> pd.DataFrame:
    """Read the institution file, keeping and renaming the columns we use."""
    df = pd.read_csv(
        path, usecols=list(INSTITUTION_COLUMNS), na_values=["NULL", "PrivacySuppressed"]
    )
    return df.rename(columns=INSTITUTION_COLUMNS)


def load_fields_of_study(path: Path) -> pd.DataFrame:
    """Read the field-of-study file, keeping and renaming the columns we use."""
    df = pd.read_csv(
        path,
        usecols=list(FIELD_OF_STUDY_COLUMNS),
        dtype={"CIPCODE": str},
        na_values=["NULL", "PrivacySuppressed"],
    )
    return df.rename(columns=FIELD_OF_STUDY_COLUMNS)


def select_research_universities(institutions: pd.DataFrame) -> pd.DataFrame:
    """Keep operating main campuses that grant graduate degrees and are R1 or R2.

    Private for-profit schools and schools with no published admission rate are dropped,
    since the simulator calibrates to each school's admission rate.
    """
    df = institutions
    mask = (
        (df["currently_operating"] == 1)
        & (df["main_campus"] == 1)
        & (df["highest_degree"] == HIGHEST_DEGREE_GRADUATE)
        & df["control"].isin([1, 2])
        & df["carnegie_basic"].isin(RESEARCH_CLASSES)
        & df["admission_rate"].between(0, 1, inclusive="right")
    )
    out = df.loc[mask].copy()
    out["research_class"] = out["carnegie_basic"].map(RESEARCH_CLASSES)
    out["control"] = out["control"].map(CONTROL_LABELS)
    out = out.drop(columns=["currently_operating", "main_campus", "highest_degree"])
    return out.sort_values("name").reset_index(drop=True)


def graduate_programs(fields: pd.DataFrame, unitids: pd.Series) -> pd.DataFrame:
    """Graduate-level programs (master's, doctoral, graduate certificate) at the given schools."""
    df = fields[
        fields["unitid"].isin(unitids) & fields["credential_level"].isin(GRAD_CREDENTIAL_LEVELS)
    ]
    df = df.dropna(subset=["cipcode", "cip_description"]).copy()
    df["cipcode"] = df["cipcode"].str.zfill(4)
    df["cip_description"] = df["cip_description"].str.strip().str.rstrip(".")
    return (
        df.drop_duplicates(["unitid", "cipcode", "credential_level"])
        .sort_values(["unitid", "cipcode", "credential_level"])
        .reset_index(drop=True)
    )
