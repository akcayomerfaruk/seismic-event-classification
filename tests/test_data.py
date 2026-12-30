import numpy as np
import pandas as pd
import pytest

from seismic_events.data import FEATURES, TARGET, generate_data, load_data


def test_dataset_is_complete_and_balanced(data):
    assert data.shape == (400, 3)
    assert not data.duplicated().any()
    assert data[TARGET].value_counts().to_dict() == {0: 200, 1: 200}


def test_each_class_lies_on_its_own_circle(data):
    radius = np.hypot(data[FEATURES[0]], data[FEATURES[1]])
    assert np.allclose(radius[data[TARGET] == 0], 10)
    assert np.allclose(radius[data[TARGET] == 1], 5)


def test_dataset_can_be_rebuilt_from_its_formula(data):
    pd.testing.assert_frame_equal(generate_data(), data, rtol=0, atol=1e-12)


def test_split_keeps_class_ratios_and_does_not_overlap(split):
    x_train, x_test, y_train, y_test = split
    assert (len(x_train), len(x_test)) == (320, 80)
    assert y_train.mean() == y_test.mean() == 0.5
    assert x_train.index.intersection(x_test.index).empty


@pytest.mark.parametrize(
    "content",
    [
        "a,b,c\n1,2,0\n",
        f"{FEATURES[0]},{FEATURES[1]},{TARGET}\n1,2,0\n1,2,3\n",
        f"{FEATURES[0]},{FEATURES[1]},{TARGET}\n1,2,0\n1,2,1\n1,2,\n",
        f"{FEATURES[0]},{FEATURES[1]},{TARGET}\n1,,0\n1,2,1\n",
    ],
    ids=["columns", "unknown label", "missing label", "missing feature"],
)
def test_invalid_files_are_rejected(tmp_path, content):
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(path)
