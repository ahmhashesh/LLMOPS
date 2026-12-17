# Breast Cancer Classification

## Project goal

This project turns an initial notebook experiment into a small, reproducible
Python application. It trains and evaluates a binary classifier, saves the
entire fitted preprocessing-and-model pipeline, and supports prediction from
that saved artifact without retraining.

The project is an educational example, not a medical diagnostic tool.

## Dataset and experiment

The application uses the Breast Cancer Wisconsin Diagnostic dataset bundled
with scikit-learn, so no separate dataset download is needed. It contains 569
samples, 30 numeric features, and two labels: `malignant` and `benign`. The
exploration notebook found no missing feature values; the class counts are 212
malignant and 357 benign samples.

The first experiments and validation are recorded in
[`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb). The notebook
inspects the feature names, labels, missing values, and class distribution,
then exercises splitting, preprocessing, training, evaluation, and a sample
prediction before the workflow is refactored into Python modules.

## ML pipeline and model

The application uses a straightforward **Logistic Regression** classifier:

1. Load the dataset from scikit-learn.
2. Make a reproducible, stratified 80/20 train/test split (seed `42` by
   default).
3. Standardize features with `StandardScaler`, fitted only on training data.
4. Fit `LogisticRegression` with `max_iter=1000` and `random_state=42` by
   default.
5. Evaluate on the held-out test set.
6. Save the fitted scaler and classifier together as one artifact, using the
   configured format: joblib or ONNX.

With the default settings, the notebook and application produce **0.982 test
accuracy** on 114 held-out samples. The confusion matrix below uses label order
`[malignant, benign]`; rows are true labels and columns are predicted labels:

| True \ Predicted | Malignant | Benign |
| --- | ---: | ---: |
| Malignant | 41 | 1 |
| Benign | 1 | 71 |

The corresponding classification report rounds to:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Malignant | 0.98 | 0.98 | 0.98 | 42 |
| Benign | 0.99 | 0.99 | 0.99 | 72 |
| Accuracy |  |  | 0.98 | 114 |
| Macro average | 0.98 | 0.98 | 0.98 | 114 |
| Weighted average | 0.98 | 0.98 | 0.98 | 114 |

## Folder structure

```text
ml-production-project/
├── notebooks/
│   └── 01_exploration.ipynb   # Initial exploration and baseline validation
├── production_app/
│   ├── __init__.py
│   ├── api.py                 # FastAPI health and prediction endpoints
│   ├── config.py              # Validated environment-based settings
│   ├── logging_config.py      # Logging setup
│   ├── data.py                # Dataset loading and train/test split
│   ├── preprocessing.py       # Reusable feature preprocessing
│   ├── training.py            # Pipeline construction and fitting
│   ├── evaluation.py          # Held-out classification metrics
│   ├── model_service.py       # Save/load artifact and predict
│   ├── schemas.py             # Pydantic request and response models
│   └── main.py                # Training and prediction workflows
├── models/                    # Generated joblib/ONNX artifact (git-ignored)
├── tests/
│   ├── test_api.py            # FastAPI endpoint tests
│   ├── test_config.py         # Configuration validation tests
│   ├── test_logging_config.py # Logging configuration tests
│   └── test_model_service.py  # Model persistence and prediction tests
├── run.py                     # Command-line entry point
├── .env.example               # Safe template for local settings
├── .pre-commit-config.yaml    # Automated formatting and linting hooks
├── pyproject.toml             # Dependencies and tool configuration
├── uv.lock                    # Locked dependency versions
└── README.md
```

## Installation

Prerequisites:

- Git, to clone the repository.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for Python
  management and dependency installation. `uv` can install the required
  Python version for you.

Install `uv` if needed:

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, use the PowerShell installer from the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Clone the repository using its Git-host URL, then enter this project directory
from the repository root, install Python 3.14, and sync the locked dependencies:

```bash
git clone https://github.com/ahmhashesh/LLMOPS.git
cd Task1/ml-production-project
uv python install 3.14
uv sync --locked
```

`uv sync --locked` creates the project environment and installs the runtime and
development dependencies from `uv.lock`. Confirm the environment:

```bash
uv run python --version
```

The project requires Python 3.14 or newer.

## Configure environment variables

Create a local `.env` from the checked-in template:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

Edit `.env` before running if you want to change the defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_ENV` | `development` | Application environment label in logs |
| `LOG_LEVEL` | `INFO` | Minimum logging severity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`) |
| `MODEL_FORMAT` | `joblib` | Artifact format: `joblib` or `onnx` |
| `MODEL_PATH` | `models/breast_cancer_logistic_regression.joblib` | Shared model path; the extension follows `MODEL_FORMAT` |
| `TEST_SIZE` | `0.2` | Fraction of the dataset held out for testing |
| `RANDOM_STATE` | `42` | Seed for reproducible stratified splitting |
| `MODEL_MAX_ITER` | `1000` | Logistic Regression maximum iterations |
| `PREDICTION_SAMPLE_INDEX` | `0` | Dataset row predicted when no index is supplied |

The `.env` file is ignored by Git; do not commit local secrets or settings.
Process environment variables take precedence over values in `.env`.
`MODEL_PATH` may be absolute or relative to the project directory. The
application replaces its extension with `.joblib` or `.onnx` according to
`MODEL_FORMAT`. Choose the format before training; prediction uses the same
setting to load the matching artifact. The ONNX model is executed with ONNX
Runtime's CPU provider.

## Run training and evaluation

From the project directory, run:

```bash
uv run python run.py train
```

The command loads and splits the dataset, fits the scaler and classifier,
reports held-out metrics, and writes the fitted pipeline using `MODEL_FORMAT`.
With the default `joblib` format it writes to `MODEL_PATH`. Running
`uv run python run.py` without a command also starts training.

By default, the training workflow then reloads the saved artifact and predicts
one held-out sample as a basic persistence check.

To select ONNX, edit `.env` before training:

```dotenv
MODEL_FORMAT=onnx
```

Then run the same training command. The training pipeline is converted to ONNX
and saved to the `MODEL_PATH` location with an `.onnx` extension; the post-save
check loads it with ONNX Runtime.

## Predict with the saved model

After training has created the artifact in the selected format, run:

```bash
uv run python run.py predict
```

Prediction loads the saved artifact (joblib or ONNX) and predicts the
configured dataset row; it does **not** retrain the model. To choose another
row, pass a zero-based index:

```bash
uv run python run.py predict --sample-index 10
```

If the artifact does not exist, run the training command first. The default
artifact location is under `models/`, which is excluded from version control.

## Use the FastAPI backend

The API serves the configured saved model. Create the model artifact first if
it does not already exist:

```bash
uv run python run.py train
```

Start the API from the project directory:

```bash
uv run uvicorn production_app.api:app --reload --reload-dir production_app
```

The server listens at `http://127.0.0.1:8000` by default. Interactive API
documentation is available at:

- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

### Check API health

Use `GET /health` to verify that the configured model artifact can be loaded:

```bash
curl http://127.0.0.1:8000/health
```

A healthy response has status `200`:

```json
{"status": "healthy", "model": "available"}
```

If the artifact is missing or cannot be loaded, the API returns status `503`:

```json
{"status": "unhealthy", "model": "unavailable"}
```

### Make a prediction

Send one observation to `POST /predict`. The request must contain exactly the
30 Task 01 feature names with numeric, finite values:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "mean radius": 17.99,
    "mean texture": 10.38,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean smoothness": 0.1184,
    "mean compactness": 0.2776,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "mean symmetry": 0.2419,
    "mean fractal dimension": 0.07871,
    "radius error": 1.095,
    "texture error": 0.9053,
    "perimeter error": 8.589,
    "area error": 153.4,
    "smoothness error": 0.006399,
    "compactness error": 0.04904,
    "concavity error": 0.05373,
    "concave points error": 0.01587,
    "symmetry error": 0.03003,
    "fractal dimension error": 0.006193,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst compactness": 0.6656,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
    "worst symmetry": 0.4601,
    "worst fractal dimension": 0.1189
  }'
```

The response contains the predicted class index and readable label:

```json
{"predicted_class": 0, "label": "malignant"}
```

Malformed observations receive a `422` validation response. Prediction
returns `503` when the configured model artifact is unavailable and `500` if
the saved model cannot produce a valid prediction.

## Run tests

```bash
uv run pytest
```
