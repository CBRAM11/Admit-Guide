# Admit-Guide

Admit-Guide helps prospective graduate students in the US do two things:

- **Estimate admission chances** for a university from GRE, TOEFL/IELTS and CGPA.
- **Find programs** that match free-text interests such as "machine learning" or "data science".

It ships as a Gradio web app, with Prometheus and Grafana monitoring in Docker Compose.

> **Status:** this is the original course prototype, restructured into a package. It uses a
> hand-built dataset of 10 universities and a rule-derived label, so its predictions are
> illustrative only. An upgrade to real university data and a properly evaluated model is in
> progress. See the [roadmap](#roadmap).

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run admit-guide
```

The UI opens at http://localhost:7860 and Prometheus metrics are served at http://localhost:8000/metrics.

### With Docker (app + Prometheus + Grafana)

```bash
docker compose up --build
```

| Service    | URL                    |
| ---------- | ---------------------- |
| App        | http://localhost:7860  |
| Metrics    | http://localhost:8000  |
| Prometheus | http://localhost:9090  |
| Grafana    | http://localhost:3000  |

### Configuration

| Variable                   | Default                                             |
| -------------------------- | --------------------------------------------------- |
| `ADMIT_GUIDE_DATA`         | `data/raw/university_admission_requirements.xlsx`   |
| `ADMIT_GUIDE_FEEDBACK`     | `var/feedback_log.txt`                              |
| `ADMIT_GUIDE_PORT`         | `7860`                                              |
| `ADMIT_GUIDE_METRICS_PORT` | `8000`                                              |

## Data

`data/processed/` holds 270 real US research universities (R1 and R2) and their 32,825 graduate
programs, built from the U.S. Department of Education's College Scorecard. Rebuild it with:

```bash
uv run python -m admit_guide.data.build --download
```

Training data comes from a seeded applicant simulator calibrated to each school's admission
rate (159,718 applications from 20,000 applicants by default):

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
| Original prototype rule | 0.777 | 0.194 | 0.086 |
| Logistic regression | 0.904 | 0.125 | 0.014 |
| Random forest | 0.900 | 0.127 | 0.021 |
| **LightGBM, tuned + calibrated** | **0.908** | **0.121** | **0.013** |
| Ceiling (simulator truth) | 0.928 | 0.106 | 0.014 |

Details, per-group results and limitations: [model card](reports/model_card.md).
Figures: [calibration](reports/figures/calibration.png), [SHAP](reports/figures/shap_summary.png).

Runs are tracked in MLflow (`mlflow.db`). Browse them with
`uv run --group train mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Project layout

```
src/admit_guide/     application package (Gradio app, data pipeline)
data/raw/            original 10-university prototype sheet
data/processed/      built university and program tables (+ manifest)
data/reference/      hand-checked graduate requirements
models/              trained model bundle (calibrated LightGBM)
reports/             metrics, model card, fairness table, figures
notebooks/           exploration, data audit, model experiments
tests/               pytest suite
deployment/          Dockerfile
monitoring/          Prometheus config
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

## How it works today

- **Admission estimate:** your scores are compared with the university's typical requirements
  (70% of the score). A Random Forest "accessibility" score for the university makes up the
  other 30%.
- **Program finder:** TF-IDF similarity between your query and each university's program areas.
- **Monitoring:** request counts, latency histograms and feedback counts are exported to Prometheus.

Known limitations: 10 universities, the label is derived from the same features the model
sees, and the student's own scores are not model inputs. The roadmap fixes all three.

## Roadmap

1. ~~Package layout, pinned dependencies, CI~~
2. ~~Real university data for 270 US research universities from College Scorecard~~
3. ~~Seeded applicant simulator calibrated to each university's admission rate~~
4. ~~LightGBM vs baselines with grouped evaluation, calibration, Optuna, SHAP and MLflow~~
5. FastAPI + Gradio app with reach/target/safe lists, SHAP explanations and semantic program search
6. Grafana dashboard, drift monitoring and a public demo on Hugging Face Spaces

## Documentation

- [Project report (PDF)](docs/report.pdf)
- [Demo video](docs/media/system_demo.mp4)

## Disclaimer

Admit-Guide is a decision-support prototype. It does not use real admissions decisions, and
its output is not a guarantee of admission.

## License

[MIT](LICENSE)
