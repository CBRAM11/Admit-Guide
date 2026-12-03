# Data card

## Summary

| Table | File | Rows | Grain |
| --- | --- | --- | --- |
| Universities | `data/processed/universities.csv` | 270 (146 R1, 124 R2; 194 public, 76 private nonprofit; 49 states, DC and Puerto Rico) | one US research university |
| Graduate programs | `data/processed/programs.csv` | 32,825 | university x CIP program x credential level |

Counts are from the build on 2026-12-03 (Scorecard institution file dated 2026-11-02, field-of-study file dated 2026-10-15).

Built by `uv run python -m admit_guide.data.build --download`. Every build writes
`data/processed/manifest.json` with the source file names, their SHA-256 hashes and row counts.

## Source

[College Scorecard](https://collegescorecard.ed.gov/data/), U.S. Department of Education.
Federal government data, public domain. We use the "Most Recent Cohorts" institution file and
field-of-study file.

## Which universities are included

An institution is kept when all of these hold:

- currently operating, main campus
- highest degree awarded is graduate (`HIGHDEG = 4`)
- public or private nonprofit (for-profit schools are excluded)
- Carnegie basic classification R1 or R2 (doctoral, very high or high research activity)
- has a published admission rate

## Columns: what is real and what is estimated

| Column(s) | Real or estimated | Notes |
| --- | --- | --- |
| name, city, state, url, control, research_class | Real | From Scorecard |
| admission_rate, sat_avg | Real | **Undergraduate** figures. Used as a proxy for overall selectivity, not graduate admission rates |
| undergrad_enrollment, tuition_* , latitude, longitude | Real | From Scorecard |
| n_grad_programs, n_doctoral_programs, program_areas | Real | Counted from the field-of-study file (master's, doctoral, graduate certificate) |
| selectivity | Derived | Percentile composite: 50% admission rate, 35% SAT average, 15% R1 flag. Relative to this set of schools |
| typical_gre, min_toefl, min_ielts, min_gpa | **Estimated** unless `requirements_source = checked` | Linear map of selectivity onto GRE 300-330, TOEFL 79-105, IELTS 6.0-7.5, GPA 3.0-3.6 |

## Checked requirements

`data/reference/grad_requirements.csv` holds requirement values someone verified on a program's
own admissions page, with the URL and the date checked. A value there replaces the estimate and
sets `requirements_source = checked`. Adding rows to this file is the main way to make the
dataset more accurate.

## Known limitations

- Scorecard admission rates and SAT scores describe undergraduate admissions. Graduate programs
  at the same school can be far more or less selective.
- Estimated requirements are a heuristic. They are ordered sensibly but are not published values.
- "Offers a program" comes from degrees awarded. It says nothing about program quality or ranking.
- Many schools no longer require the GRE. The `typical_gre` column is a typical score among
  applicants who submit one.

## Simulated applications

`uv run python -m admit_guide.simulate --applicants 20000 --seed 42` writes
`data/simulated/applications.csv.gz` (one row per application, not committed) and
`data/simulated/summary.json` (committed). Same seed, same data.

How it works (all in `src/admit_guide/simulate.py`):

1. **Applicants.** A hidden ability score drives correlated GRE, GPA, TOEFL (international
   applicants only, 50%), publications, research months, statement and letter strength (1-5) and
   undergraduate tier (1-5). Work experience is independent. Each applicant picks one of 14
   popular graduate fields.
2. **School choice.** Each applicant applies to 4-12 schools that award a graduate degree in
   their field (from the field-of-study data), mostly near their own level and slightly above it.
3. **Decision.** Log-odds = school intercept + weighted gaps to the school's typical GRE and GPA
   floor + a TOEFL shortfall penalty + research, experience, statement, letters, undergraduate
   tier + **hidden noise** (sd 0.8) for everything an application form never shows.
4. **Calibration.** Each school's intercept is solved so its mean admit probability equals its
   target: Scorecard admission rate x 0.8, clipped to 3%-75%.
5. **Outcome.** `admitted` is a Bernoulli draw from `true_admit_prob`. Both are saved, so a model
   can be scored against the best achievable predictions.

Default run (20,000 applicants): 159,825 applications across all 270 schools, overall admit
rate 49.7%. The true probabilities reach ROC-AUC 0.879 against the outcomes on the test split,
which is the ceiling for any model.

The weights were softened on 2026-12-03 (from a first version with ceiling 0.928) because the
first version gave near-certain answers, such as 98% at one school and 0.2% at another for
the same average applicant. Applicants also spread their applications more widely now.

What this means: the model learns the simulator's rules, not real admissions. The rules are
plausible and documented, and the weights live in `SimulationConfig` so they can be changed and
the whole pipeline rerun.

## Intended use

Training and demonstrating the Admit-Guide model with simulated applicants (see the applicant
simulator). Not for making real admission decisions.
