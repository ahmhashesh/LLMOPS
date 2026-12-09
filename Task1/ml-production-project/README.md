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

Set `APP_ENV`, `LOG_LEVEL`, `MODEL_PATH`, `TEST_SIZE`, and `RANDOM_STATE` in a
local `.env` file (see `.env.example`) to configure the application.

The workflow uses a fixed random seed and a stratified 80/20 split. It fits
scaling only on the training partition, reports held-out classification
metrics, demonstrates a sample prediction, and saves the fitted pipeline to
`models/breast_cancer_logistic_regression.joblib`.
