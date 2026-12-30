"""Training, evaluating and using the decision tree."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from seismic_events.data import CLASS_NAMES, FEATURES, SEED

# On equal scores the first candidate wins, so simpler trees are listed first.
PARAMETER_GRID = {
    "max_depth": [1, 2, 3, 4, 6, None],
    "min_samples_leaf": [10, 5, 2, 1],
}


def train(features: pd.DataFrame, labels: pd.Series) -> GridSearchCV:
    """Choose the tree settings with 5-fold cross-validation on the training set."""
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        PARAMETER_GRID,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        refit=True,
    )
    return search.fit(features, labels)


def evaluate(model: DecisionTreeClassifier, features: pd.DataFrame, labels: pd.Series) -> dict:
    """Measure the model; precision, recall and F1 refer to the event class."""
    predicted = model.predict(features)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=list(CLASS_NAMES)).tolist(),
    }


def predict_one(model: DecisionTreeClassifier, energy: float, variation: float) -> str:
    """Return the class name of a single sample."""
    if not np.isfinite([energy, variation]).all():
        raise ValueError("Both inputs must be finite numbers.")
    sample = pd.DataFrame([[energy, variation]], columns=FEATURES)
    return CLASS_NAMES[int(model.predict(sample)[0])]
