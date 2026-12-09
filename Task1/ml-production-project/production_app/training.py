"""Model construction and training."""

import logging

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_MAX_ITER, RANDOM_STATE
from production_app.data import DatasetSplit
from production_app.preprocessing import create_preprocessor

logger = logging.getLogger(__name__)


def train_model(
    split: DatasetSplit,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit preprocessing and logistic regression using the training partition."""
    logger.info("Training logistic regression on %d samples", len(split.train_targets))
    model = Pipeline(
        steps=[
            ("scaler", create_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=MODEL_MAX_ITER,
                    random_state=random_state,
                ),
            ),
        ]
    )
    try:
        model.fit(split.train_features, split.train_targets)
    except TypeError, ValueError:
        logger.exception("Model training failed")
        raise
    logger.info("Model training completed")
    return model
