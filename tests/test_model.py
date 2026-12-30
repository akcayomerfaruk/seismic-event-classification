import pytest

from seismic_events.model import evaluate, predict_one


def test_simplest_tree_is_selected(search):
    assert search.best_params_ == {"max_depth": 2, "min_samples_leaf": 10}
    assert search.best_estimator_.get_n_leaves() == 3


def test_only_the_energy_feature_is_used(search):
    tree = search.best_estimator_.tree_
    assert {int(index) for index in tree.feature if index >= 0} == {0}
    thresholds = sorted(tree.threshold[tree.feature >= 0])
    assert thresholds == pytest.approx([-7.270, 7.270], abs=0.001)


def test_test_set_metrics(search, split):
    _, x_test, _, y_test = split
    metrics = evaluate(search.best_estimator_, x_test, y_test)
    assert metrics["accuracy"] == metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == [[40, 0], [0, 40]]


@pytest.mark.parametrize(
    ("energy", "variation", "expected"),
    [(-9.8, -1.4, "No event"), (4.5, 0.0, "Event"), (9.8, 1.4, "No event")],
)
def test_single_predictions(search, energy, variation, expected):
    assert predict_one(search.best_estimator_, energy, variation) == expected


def test_non_finite_input_is_rejected(search):
    with pytest.raises(ValueError):
        predict_one(search.best_estimator_, float("nan"), 0.0)
