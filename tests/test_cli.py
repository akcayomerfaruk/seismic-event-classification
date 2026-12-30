import json

import pytest
from conftest import DATA_PATH

from seismic_events.cli import main
from seismic_events.data import load_data


def test_report_writes_metrics_and_figures(tmp_path):
    main(
        ["--data", str(DATA_PATH), "report", "--results", str(tmp_path), "--figures", str(tmp_path)]
    )
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["samples"] == {"total": 400, "train": 320, "test": 80}
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_predict_prints_the_class(capsys):
    main(["--data", str(DATA_PATH), "predict", "--energy", "4.5", "--variation", "0"])
    assert capsys.readouterr().out.strip() == "Event"


def test_generated_file_can_be_loaded(tmp_path):
    path = tmp_path / "generated.csv"
    main(["generate", "--output", str(path)])
    assert len(load_data(path)) == 400


def test_missing_file_ends_with_an_error():
    with pytest.raises(SystemExit) as error:
        main(["--data", "missing.csv", "predict", "--energy", "1", "--variation", "0"])
    assert error.value.code == 2
