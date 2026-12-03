"""Build data/processed/ from College Scorecard.

Usage:
    uv run python -m admit_guide.data.build --download
    uv run python -m admit_guide.data.build --institutions path.csv --fields path.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from admit_guide.data import scorecard
from admit_guide.data.programs import area_for, summarize_programs
from admit_guide.data.requirements import attach_requirements, load_overrides, selectivity_score
from admit_guide.data.schema import programs_schema, universities_schema

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw" / "scorecard"
OUT_DIR = REPO_ROOT / "data" / "processed"
OVERRIDES = REPO_ROOT / "data" / "reference" / "grad_requirements.csv"

COLUMN_ORDER = list(universities_schema.columns)


def build(institutions_csv: Path, fields_csv: Path, overrides_csv: Path = OVERRIDES):
    """Return the validated (universities, programs) tables."""
    institutions = scorecard.load_institutions(institutions_csv)
    unis = scorecard.select_research_universities(institutions)

    fields = scorecard.load_fields_of_study(fields_csv)
    programs = scorecard.graduate_programs(fields, unis["unitid"])
    programs["area"] = programs["cipcode"].map(area_for)

    unis = unis.merge(summarize_programs(programs), on="unitid", how="left")
    unis[["n_grad_programs", "n_doctoral_programs"]] = (
        unis[["n_grad_programs", "n_doctoral_programs"]].fillna(0).astype(int)
    )
    unis["selectivity"] = selectivity_score(unis)
    unis = attach_requirements(unis, load_overrides(overrides_csv))
    unis = unis.drop(columns=["carnegie_basic"])[COLUMN_ORDER]

    return universities_schema.validate(unis), programs_schema.validate(programs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(unis: pd.DataFrame, programs: pd.DataFrame, sources: dict[str, Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    unis.to_csv(out_dir / "universities.csv", index=False)
    programs.to_csv(out_dir / "programs.csv", index=False)
    manifest = {
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "U.S. Department of Education, College Scorecard (public domain)",
        "source_files": {k: {"name": p.name, "sha256": _sha256(p)} for k, p in sources.items()},
        "universities": len(unis),
        "universities_by_class": unis["research_class"].value_counts().to_dict(),
        "requirements_checked": int((unis["requirements_source"] == "checked").sum()),
        "graduate_programs": len(programs),
        "outputs": {name: _sha256(out_dir / name) for name in ["universities.csv", "programs.csv"]},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch the latest Scorecard files")
    parser.add_argument("--institutions", type=Path, help="institution-level CSV")
    parser.add_argument("--fields", type=Path, help="field-of-study CSV")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    if args.download:
        paths = scorecard.download(RAW_DIR)
    elif args.institutions and args.fields:
        paths = {"institution": args.institutions, "field_of_study": args.fields}
    else:
        parser.error("pass --download, or both --institutions and --fields")

    unis, programs = build(paths["institution"], paths["field_of_study"])
    manifest = write(unis, programs, paths, args.out)
    print(json.dumps({k: manifest[k] for k in ["universities", "graduate_programs"]}))


if __name__ == "__main__":
    main()
