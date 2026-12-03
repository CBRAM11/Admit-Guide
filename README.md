# Admit-Guide

Admit-Guide estimates graduate admission chances at **270 real US research universities** and
explains them. Enter your profile once and get:

- a **reach / target / safer** list of every school offering your field, with filters for
  state, school type and tuition;
- a **per-school explanation** of what raised or lowered your chance (SHAP);
- a **program finder** over 32,825 graduate programs, ranked by match and by your chance.

It runs as a FastAPI service with a Gradio UI, a JSON API and Prometheus metrics, packaged with
Docker Compose alongside Prometheus and Grafana.

![School list](docs/images/app_school_list.png)

> Chances come from a LightGBM model trained on **simulated** applicants calibrated to each
> school's published admission rate. It is a planning aid, not a prediction of real decisions.
> See the [data card](DATA_CARD.md) and [model card](reports/model_card.md).

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run admit-guide
```

The UI opens at http://localhost:7860, the API docs at http://localhost:7860/docs and
Prometheus metrics at http://localhost:7860/metrics.

### With Docker (app + Prometheus + Grafana)

```bash
docker compose up --build
```

| Service    | URL                    |
| ---------- | ---------------------- |
| App + API  | http://localhost:7860  |
| Prometheus | http://localhost:9090  |
| Grafana    | http://localhost:3000  |

Grafana opens straight onto the provisioned **Admit-Guide** dashboard (anonymous read-only
access; admin login `admin` / `admin`): request rate and p50/p95 latency per endpoint,
invalid requests, the distribution of predicted chances, UI actions and the helpful-feedback
share.

### Configuration

| Variable                   | Default                                             |
| -------------------------- | --------------------------------------------------- |
| `ADMIT_GUIDE_PROCESSED`    | `data/processed`                                    |
| `ADMIT_GUIDE_MODEL`        | `models/admit_model.joblib`                         |
| `ADMIT_GUIDE_FEEDBACK`     | `var/feedback.jsonl`                                |
| `ADMIT_GUIDE_PROFILE_LOG`  | `var/profiles.jsonl` (`off` disables)               |
| `ADMIT_GUIDE_PORT`         | `7860`                                              |

## Data

`data/processed/` holds 270 real US research universities (R1 and R2) and their 32,825 graduate
programs, built from the U.S. Department of Education's College Scorecard. Rebuild it with:

```bash
uv run python -m admit_guide.data.build --download
```

Training data comes from a seeded applicant simulator calibrated to each school's admission
rate (159,825 applications from 20,000 applicants by default):

```bash
uv run python -m admit_guide.simulate --applicants 20000 --seed 42
```

Graduate test requirements are estimated from selectivity unless checked against a program's
own page. See the [data card](DATA_CARD.md) for what is real, what is estimated, and why.

## Model results

Trained with `uv run python -m admit_guide.train` (Optuna, 25 trials). The test set is
applications from **applicants and universities never seen in training**. "Ceiling" is the
simulator's true probability, the best any model can do.

| Model | ROC-AUC | Brier | ECE |
| --- | --- | --- | --- |
| Original prototype rule | 0.771 | 0.194 | 0.043 |
| Logistic regression | 0.847 | 0.158 | 0.013 |
| Random forest | 0.842 | 0.161 | 0.020 |
| **LightGBM, tuned + calibrated** | **0.849** | **0.157** | **0.017** |
| Ceiling (simulator truth) | 0.879 | 0.140 | 0.012 |

Details, per-group results and limitations: [model card](reports/model_card.md).
Figures: [calibration](reports/figures/calibration.png), [SHAP](reports/figures/shap_summary.png).

Runs are tracked in MLflow (`mlflow.db`). Browse them with
`uv run --group train mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Monitoring and drift

Each scored profile is appended to `var/profiles.jsonl` with only the numeric and
categorical inputs (no names, emails or free text). The drift report compares those live
profiles with the training applicants using the Population Stability Index per feature:

```bash
uv run python -m admit_guide.drift      # writes reports/drift_report.md
```

PSI under 0.1 is stable, 0.1-0.25 a moderate shift, and over 0.25 suggests retraining. The
command exits with status 1 on a major shift, so it can gate a scheduled retraining job.

## Public demo (Hugging Face Spaces)

`.github/workflows/deploy-space.yml` pushes the Docker app to a Hugging Face Space after every
merge to `main` (or on demand from the Actions tab). To turn it on:

1. Create a free Hugging Face account and a write-access token (Settings > Access Tokens).
2. In this repository's Settings > Secrets and variables > Actions, add the secret
   `HF_TOKEN` and the variable `HF_SPACE` (for example `your-name/admit-guide`).
3. Run the workflow once. The Space is created if it doesn't exist.

Until both are set, the job is skipped.

## Project layout

```
src/admit_guide/     package: data pipeline, simulator, features, training, service, API, UI
data/raw/            original 10-university prototype sheet
data/processed/      built university and program tables (+ manifest)
data/reference/      hand-checked graduate requirements
models/              trained model bundle (calibrated LightGBM)
reports/             metrics, model card, fairness table, figures
notebooks/           exploration, data audit, model experiments
tests/               pytest suite
deployment/          Dockerfile, Hugging Face Space README
monitoring/          Prometheus config, Grafana datasource and dashboard
docs/                report, proposal, figures, demo video
```

## Development

```bash
uv sync                       # installs runtime + dev dependencies
uv run ruff check .           # lint
uv run ruff format .          # format
uv run pytest                 # tests
uv run pre-commit install     # optional: run checks on every commit
```

CI runs lint, tests and a Docker build on every pull request.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/health` | Status and number of universities |
| GET | `/api/universities` | Names and ids for the school picker |
| POST | `/api/predict` | Chance at one school, with top factors |
| POST | `/api/recommend` | Chance at every school offering your field, bucketed, with filters |
| POST | `/api/programs` | Program search, optionally with your chance per result |
| GET | `/metrics` | Prometheus metrics (requests, latency, errors, predicted-probability histogram, feedback) |

```bash
curl -s localhost:7860/api/predict -H 'content-type: application/json' \
  -d '{"profile": {"gre": 322, "gpa": 3.6, "field": "Computer Science"}, "unitid": 134130}'
```

Inputs are validated (GRE 260-340, GPA 0-4, TOEFL 0-120, IELTS 0-9, ratings 1-5); IELTS is
converted to a TOEFL equivalent with the ETS comparison table. Interactive docs: `/docs`.

| Explain one school | Find programs |
| --- | --- |
| ![Explain](docs/images/app_explain.png) | ![Programs](docs/images/app_programs.png) |

## Roadmap

1. ~~Package layout, pinned dependencies, CI~~
2. ~~Real university data for 270 US research universities from College Scorecard~~
3. ~~Seeded applicant simulator calibrated to each university's admission rate~~
4. ~~LightGBM vs baselines with grouped evaluation, calibration, Optuna, SHAP and MLflow~~
5. ~~FastAPI + Gradio app with reach/target/safe lists, SHAP explanations and program search~~
6. ~~Grafana dashboard, drift monitoring and a public demo on Hugging Face Spaces~~

## Documentation

- [Project report (PDF)](docs/report.pdf)
- [Demo video](docs/media/system_demo.mp4)

## Disclaimer

Admit-Guide is a decision-support prototype. It does not use real admissions decisions, and
its output is not a guarantee of admission.

## License

[MIT](LICENSE)
