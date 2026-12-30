# Seismic Event Classification

[![CI](https://github.com/akcayomerfaruk/seismic-event-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/akcayomerfaruk/seismic-event-classification/actions/workflows/ci.yml)

A small, readable machine learning project: a decision tree looks at two numeric features and labels a sample as **event** or **no event**. It covers data checks, model selection, evaluation on a held-out test set and the rules the model learned.

The data is a **geometric simulation for learning purposes**. The model is not suitable for detecting real earthquakes (see [Limitations](#limitations)).

| Samples | Decision regions |
| :---: | :---: |
| ![Samples by feature values](docs/figures/samples.png) | ![Decision regions and test samples](docs/figures/decision-regions.png) |

## Results

| Measure | Value |
| --- | --- |
| Test samples classified correctly | 80 of 80 |
| Accuracy, precision, recall, F1 (test set) | 1.00 |
| Mean F1 in 5-fold cross-validation | 1.00 |
| Selected tree | depth 2, 3 leaves |

The perfect score says more about the data than about the model. The two classes lie on circles with radii 5 and 10, so two thresholds on a single feature are enough to separate these samples:

```text
|--- underground_wave_energy <= 7.270
|   |--- underground_wave_energy <= -7.270
|   |   |--- class: 0
|   |--- underground_wave_energy >  -7.270
|   |   |--- class: 1
|--- underground_wave_energy >  7.270
|   |--- class: 0
```

All values are in [results/metrics.json](results/metrics.json).

## Getting started

[Python 3.12](https://www.python.org) or newer is required.

```bash
git clone https://github.com/akcayomerfaruk/seismic-event-classification.git
cd seismic-event-classification
python -m venv .venv
.venv\Scripts\activate        # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

| Command | What it does |
| --- | --- |
| `seismic-events report` | Trains and evaluates the model, then refreshes the metrics and figures |
| `seismic-events predict --energy 4.5 --variation 0` | Classifies one sample |
| `seismic-events generate --output new.csv` | Rebuilds the dataset from its formula |
| `jupyter lab notebooks` | Opens the notebook |
| `pytest` | Runs the tests |
| `ruff check .` | Checks the code style |

Run the commands in the project folder.

## Project structure

```text
├── data/                  Dataset and data dictionary
├── docs/                  Methodology and figures
├── notebooks/             Step-by-step analysis
├── results/               Metrics written by the report command
├── src/seismic_events/    Data checks, model, figures and command line
└── tests/                 Tests for the data, the model and the commands
```

## Documentation

- [Methodology](docs/methodology.md): data split, model selection, metrics and findings
- [Data dictionary](data/README.md): columns, checks and origin of the dataset

## Limitations

- The data is simulated and has no documented physical units.
- Training, validation and test samples come from the same regular pattern, so the scores do not show how the model would behave under new conditions.
- The tree uses only `underground_wave_energy`. It does not learn the circular shape, and samples between or outside the circles are labelled by the thresholds alone.

A real application would need documented sensor measurements, event times and an independent test set.

## License

Released under the [MIT License](LICENSE).
