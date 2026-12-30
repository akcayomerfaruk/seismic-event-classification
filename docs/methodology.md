# Methodology

## Data checks

The file is rejected if its columns differ from the expected ones, if a label is missing or is not 0 or 1, or if a feature is not a finite number. The dataset passes every check, so no row was removed or filled in.

## Split

80% of the samples are used for training (320) and 20% for testing (80). Class ratios are preserved and the random seed is 42. The test set is not used for choosing the model.

## Model selection

A decision tree was chosen because its thresholds can be read directly. Two settings are compared with stratified 5-fold cross-validation on the training set, using the F1 score:

| Setting | Values |
| --- | --- |
| `max_depth` | 1, 2, 3, 4, 6, unlimited |
| `min_samples_leaf` | 10, 5, 2, 1 |

On equal scores, the smaller depth and then the larger leaf size is preferred. Many combinations reach an F1 of 1.00, and the simplest of them is selected: `max_depth=2`, `min_samples_leaf=10`.

## Evaluation

Precision, recall and F1 refer to the **event** class. The selected tree classifies all 80 test samples correctly.

![Test set confusion matrix](figures/confusion-matrix.png)

## Findings

- Both classes cover the same range of `vibration_axis_variation`, and the tree never splits on it.
- The thresholds, about -7.270 and 7.270, fall in the gap between the two arcs on the energy axis.
- The distance from the origin alone would separate the classes. The tree approximates this with two vertical boundaries, which is only valid inside the range of the data.

## Notebook and package

The notebook contains the full analysis step by step. The package in `src/seismic_events` uses the same split, settings and metrics, and adds the dataset generator, the command line and the tests. The notebook writes its own files to `output/`, which is not part of the repository.
