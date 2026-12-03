"""Pandera schemas for the processed datasets. The build fails if a check fails."""

import pandera.pandas as pa

universities_schema = pa.DataFrameSchema(
    {
        "unitid": pa.Column(int, unique=True),
        "name": pa.Column(str),
        "city": pa.Column(str, nullable=True),
        "state": pa.Column(str, pa.Check.str_length(2, 2)),
        "url": pa.Column(str, nullable=True),
        "control": pa.Column(str, pa.Check.isin(["Public", "Private nonprofit"])),
        "research_class": pa.Column(str, pa.Check.isin(["R1", "R2"])),
        "admission_rate": pa.Column(float, pa.Check.in_range(0, 1, include_min=False)),
        "sat_avg": pa.Column(float, pa.Check.in_range(400, 1600), nullable=True),
        "undergrad_enrollment": pa.Column(float, pa.Check.ge(0), nullable=True),
        "tuition_in_state": pa.Column(float, pa.Check.ge(0), nullable=True),
        "tuition_out_of_state": pa.Column(float, pa.Check.ge(0), nullable=True),
        "latitude": pa.Column(float, pa.Check.in_range(-90, 90), nullable=True),
        "longitude": pa.Column(float, pa.Check.in_range(-180, 180), nullable=True),
        "selectivity": pa.Column(float, pa.Check.in_range(0, 1)),
        "typical_gre": pa.Column(int, pa.Check.in_range(260, 340)),
        "min_toefl": pa.Column(int, pa.Check.in_range(0, 120)),
        "min_ielts": pa.Column(float, pa.Check.in_range(0, 9)),
        "min_gpa": pa.Column(float, pa.Check.in_range(0, 4)),
        "requirements_source": pa.Column(str, pa.Check.isin(["checked", "estimated"])),
        "n_grad_programs": pa.Column(int, pa.Check.ge(0)),
        "n_doctoral_programs": pa.Column(int, pa.Check.ge(0)),
        "program_areas": pa.Column(str, nullable=True),
    },
    strict=True,
    coerce=True,
)

programs_schema = pa.DataFrameSchema(
    {
        "unitid": pa.Column(int),
        "cipcode": pa.Column(str, pa.Check.str_matches(r"^\d{4}$")),
        "cip_description": pa.Column(str),
        "credential_level": pa.Column(int, pa.Check.isin([5, 6, 8])),
        "credential_description": pa.Column(str, nullable=True),
        "area": pa.Column(str),
    },
    unique=["unitid", "cipcode", "credential_level"],
    strict=True,
    coerce=True,
)
