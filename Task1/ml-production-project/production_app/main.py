"""End-to-end training and evaluation workflow."""

import logging

from production_app.config import MODEL_PATH
from production_app.data import load_dataset, split_dataset
from production_app.evaluation import evaluate_model
from production_app.logging_config import configure_logging
from production_app.model_service import predict_sample, save_model
from production_app.training import train_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Train, evaluate, persist, and demonstrate the classification model."""
    configure_logging()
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
