"""End-to-end training and evaluation workflow."""

import argparse
import logging

from production_app.config import APP_ENV, MODEL_PATH
from production_app.data import load_dataset, split_dataset
from production_app.evaluation import evaluate_model
from production_app.logging_config import configure_logging
from production_app.model_service import load_model, predict_sample, save_model
from production_app.training import train_model

logger = logging.getLogger(__name__)


def train_workflow() -> None:
    """Train, evaluate, and persist the classification pipeline."""
    dataset = load_dataset()
    split = split_dataset(dataset)
    model = train_model(split)
    results = evaluate_model(
        model,
        split.test_features,
        split.test_targets,
        dataset.target_names,
    )
    save_model(model)

    label, probabilities = predict_sample(
        model,
        split.test_features[0],
        dataset.target_names,
    )
    logger.info("Loaded %d samples with %d features", *dataset.features.shape)
    logger.info("Held-out accuracy: %.3f", results.accuracy)
    logger.info("Classification report:\n%s", results.report)
    logger.info("Confusion matrix: %s", results.confusion)
    logger.info("Sample prediction: %s (probabilities: %s)", label, probabilities)
    logger.info("Saved model to %s", MODEL_PATH)


def predict_workflow(sample_index: int = 0) -> None:
    """Load the saved pipeline and predict a dataset sample without training."""
    dataset = load_dataset()
    if not 0 <= sample_index < len(dataset.features):
        raise ValueError(
            f"sample_index must be between 0 and {len(dataset.features) - 1}"
        )

    model = load_model()
    label, probabilities = predict_sample(
        model,
        dataset.features[sample_index],
        dataset.target_names,
    )
    logger.info(
        "Prediction for dataset sample %d: %s (probabilities: %s)",
        sample_index,
        label,
        probabilities,
    )


def main() -> None:
    """Choose the training or saved-model prediction workflow."""
    parser = argparse.ArgumentParser(description="Breast cancer classification app")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("train", "predict"),
        default="train",
        help="train and save a model, or predict with the saved model",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="dataset row to predict when command is 'predict'",
    )
    args = parser.parse_args()

    configure_logging()
    logger.info("Application environment: %s", APP_ENV)
    if args.command == "train":
        train_workflow()
    else:
        predict_workflow(args.sample_index)
