"""Group graduate programs (CIP codes) into broad areas used by the app and the model."""

from __future__ import annotations

import pandas as pd

# 4-digit CIP prefixes checked first, then 2-digit families.
SPECIFIC_AREAS = {
    "3070": "Data Science",
    "3008": "Mathematics & Statistics",
    "1110": "Computer Science",
    "5213": "Business Analytics",
    "1407": "Chemical Engineering",
    "1408": "Civil Engineering",
    "1409": "Computer Engineering",
    "1410": "Electrical Engineering",
    "1419": "Mechanical Engineering",
    "1402": "Aerospace Engineering",
    "1405": "Biomedical Engineering",
    "1435": "Industrial Engineering",
    "1418": "Materials Engineering",
}

FAMILY_AREAS = {
    "11": "Computer Science",
    "14": "Engineering",
    "15": "Engineering Technology",
    "26": "Biological Sciences",
    "27": "Mathematics & Statistics",
    "30": "Interdisciplinary",
    "40": "Physical Sciences",
    "42": "Psychology",
    "45": "Social Sciences",
    "51": "Health",
    "52": "Business",
    "13": "Education",
    "22": "Law",
    "09": "Communication",
    "50": "Arts",
    "54": "History",
    "23": "English",
    "16": "Languages",
    "44": "Public Policy",
    "04": "Architecture",
    "03": "Environmental Science",
    "01": "Agriculture",
    "05": "Area & Cultural Studies",
    "38": "Philosophy & Religion",
    "39": "Philosophy & Religion",
    "19": "Human Sciences",
    "43": "Criminal Justice & Security",
    "31": "Kinesiology & Recreation",
    "24": "Liberal Arts",
    "25": "Library Science",
    "29": "Military Technologies",
    "60": "Health",
    "61": "Health",
}


def area_for(cipcode: str) -> str:
    code = str(cipcode).zfill(4)
    return SPECIFIC_AREAS.get(code) or FAMILY_AREAS.get(code[:2], "Other")


def summarize_programs(programs: pd.DataFrame) -> pd.DataFrame:
    """Per university: number of graduate programs, doctoral count and its main areas."""
    df = programs.assign(area=programs["cipcode"].map(area_for))
    grouped = df.groupby("unitid")
    areas = grouped["area"].agg(lambda s: "; ".join(s.value_counts().index[:8]))
    return pd.DataFrame(
        {
            "n_grad_programs": grouped["cipcode"].nunique(),
            "n_doctoral_programs": grouped.apply(
                lambda g: g.loc[g["credential_level"] == 6, "cipcode"].nunique(),
                include_groups=False,
            ),
            "program_areas": areas,
        }
    ).reset_index()
