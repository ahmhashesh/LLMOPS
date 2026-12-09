# ML Production Project

Reproducible Breast Cancer Wisconsin classification with a scikit-learn
logistic-regression pipeline.

## Project layout

- `notebooks/01_exploration.ipynb`: dataset exploration and validated baseline
- `production_app/`: separated data, preprocessing, training, evaluation, and model-service code
- `models/`: generated model artifacts (excluded from version control)
- `run.py`: command-line runner

## Setup

Install [uv](https://docs.astral.sh/uv/) and sync the locked dependencies:

```bash
uv sync
```

Run the end-to-end workflow:

```bash
uv run python run.py
```

This trains and saves the model. To load the saved model and predict a sample
without retraining:

```bash
uv run python run.py predict
```

Set `APP_ENV`, `LOG_LEVEL`, `MODEL_PATH`, `TEST_SIZE`, `RANDOM_STATE`,
`MODEL_MAX_ITER`, and `PREDICTION_SAMPLE_INDEX` in a local `.env` file (see
`.env.example`) to configure the application. Pydantic validates these
settings before the workflow starts.

By default, the workflow uses a fixed random seed and stratified 80/20 split.
It fits scaling only on the training partition, reports held-out classification
metrics, saves the fitted pipeline, then reloads that artifact for sample
inference.

Run the automated tests with:

```bash
uv run pytest
```

Run the configured formatters, linter, and pre-commit hooks with:

```bash
uv run ruff check --fix
uv run ruff format
uv run black --check production_app run.py
uv run pre-commit install --config .pre-commit-config.yaml --install-hooks
uv run pre-commit run --config .pre-commit-config.yaml --files production_app/*.py run.py
```
