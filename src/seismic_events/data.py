"""Generating, loading, checking and splitting the dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["underground_wave_energy", "vibration_axis_variation"]
TARGET = "seismic_event_detected"
CLASS_NAMES = {0: "No event", 1: "Event"}
SEED = 42

RADIUS_BY_CLASS = {0: 10, 1: 5}
POINTS_PER_ARC = 100


def generate_data() -> pd.DataFrame:
    """Rebuild the dataset: a right and a left arc of one circle for each class."""
    variation = np.linspace(-3, 3, POINTS_PER_ARC)
    arcs = []
    for class_id, radius in RADIUS_BY_CLASS.items():
        energy = np.sqrt(radius**2 - variation**2)
        for features in ((energy, variation), (-energy, -variation)):
            arc = pd.DataFrame(dict(zip(FEATURES, features, strict=True)))
            arcs.append(arc.assign(**{TARGET: class_id}))
    return pd.concat(arcs, ignore_index=True)


def load_data(path: Path) -> pd.DataFrame:
    """Read the CSV file and reject anything that does not match the schema."""
    data = pd.read_csv(path)
    if list(data.columns) != [*FEATURES, TARGET]:
        raise ValueError(f"Expected the columns {[*FEATURES, TARGET]}, found {list(data.columns)}.")
    if data[TARGET].isna().any() or set(data[TARGET]) != set(CLASS_NAMES):
        raise ValueError(f"The column {TARGET} must contain the labels 0 and 1 only.")
    if not np.isfinite(data[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("The feature columns must contain finite numbers only.")
    return data


def split_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train, y_test (80/20, class ratios preserved)."""
    return train_test_split(
        data[FEATURES], data[TARGET], test_size=0.20, stratify=data[TARGET], random_state=SEED
    )
