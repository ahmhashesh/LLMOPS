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
│   ├── config.py              # Validated environment-based settings
│   ├── logging_config.py      # Logging setup
│   ├── data.py                # Dataset loading and train/test split
│   ├── preprocessing.py       # Reusable feature preprocessing
│   ├── training.py            # Pipeline construction and fitting
│   ├── evaluation.py          # Held-out classification metrics
│   ├── model_service.py       # Save/load artifact and predict
│   └── main.py                # Training and prediction workflows
├── models/                    # Generated joblib/ONNX artifact (git-ignored)
├── tests/                     # Configuration, logging, and model tests
├── run.py                     # Command-line entry point
├── .env.example               # Safe template for local settings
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
git clone <repository-url>
cd Task1/ml-production-project
uv python install 3.14
uv sync --locked
```

Replace `<repository-url>` with the clone URL shown by your Git host.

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

## Run tests

```bash
uv run pytest
```
