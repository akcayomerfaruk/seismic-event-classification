from pathlib import Path

import pytest

from seismic_events.data import load_data, split_data
from seismic_events.model import train

DATA_PATH = Path(__file__).parents[1] / "data" / "seismic_activity.csv"


@pytest.fixture(scope="session")
def data():
    return load_data(DATA_PATH)


@pytest.fixture(scope="session")
def split(data):
    return split_data(data)


@pytest.fixture(scope="session")
def search(split):
    x_train, _, y_train, _ = split
    return train(x_train, y_train)
