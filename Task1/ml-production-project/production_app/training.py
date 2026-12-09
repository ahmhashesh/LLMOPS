"""Model construction and training."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import RANDOM_STATE
from production_app.data import DatasetSplit
from production_app.preprocessing import create_preprocessor


def train_model(
    split: DatasetSplit,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit preprocessing and logistic regression using the training partition."""
    model = Pipeline(
        steps=[
            ("scaler", create_preprocessor()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=random_state),
            ),
        ]
    )
    model.fit(split.train_features, split.train_targets)
    return model
