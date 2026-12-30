"""Figures used in the README and the documentation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier

from seismic_events.data import CLASS_NAMES, FEATURES, TARGET

COLORS = {0: "#186585", 1: "#A94827"}
MARKERS = {0: "o", 1: "^"}
REGION_COLORS = ListedColormap(["#D4E9F2", "#F8E3D7"])


def _draw_samples(ax: Axes, features: pd.DataFrame, labels: pd.Series, size: int) -> None:
    for class_id, class_name in CLASS_NAMES.items():
        group = features.loc[labels == class_id]
        ax.scatter(
            group[FEATURES[0]],
            group[FEATURES[1]],
            s=size,
            color=COLORS[class_id],
            marker=MARKERS[class_id],
            label=class_name,
        )
    ax.set(xlabel="Underground wave energy", ylabel="Vibration axis variation")
    ax.legend()


def save_samples(data: pd.DataFrame, path: Path) -> None:
    """Draw every sample by its two features."""
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    _draw_samples(ax, data[FEATURES], data[TARGET], size=12)
    ax.set_title("Samples by feature values")
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_decision_regions(
    model: DecisionTreeClassifier, features: pd.DataFrame, labels: pd.Series, path: Path
) -> None:
    """Draw the areas the tree assigns to each class, with the test samples on top."""
    x = np.linspace(features[FEATURES[0]].min() - 1, features[FEATURES[0]].max() + 1, 300)
    y = np.linspace(features[FEATURES[1]].min() - 0.4, features[FEATURES[1]].max() + 0.4, 150)
    mesh_x, mesh_y = np.meshgrid(x, y)
    grid = pd.DataFrame({FEATURES[0]: mesh_x.ravel(), FEATURES[1]: mesh_y.ravel()})
    regions = model.predict(grid).reshape(mesh_x.shape)

    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.pcolormesh(mesh_x, mesh_y, regions, shading="auto", cmap=REGION_COLORS)
    _draw_samples(ax, features, labels, size=24)
    ax.set_title("Decision regions and test samples")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    """Draw the confusion matrix of the test set."""
    fig, ax = plt.subplots(figsize=(5.7, 4.1), layout="constrained")
    ConfusionMatrixDisplay(np.array(matrix), display_labels=list(CLASS_NAMES.values())).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set(title="Test set confusion matrix", xlabel="Predicted class", ylabel="True class")
    fig.savefig(path, dpi=180)
    plt.close(fig)
