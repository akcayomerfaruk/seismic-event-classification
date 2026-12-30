"""Command line entry point."""

import argparse
import json
from pathlib import Path

from sklearn.tree import export_text

from seismic_events import plots
from seismic_events.data import FEATURES, generate_data, load_data, split_data
from seismic_events.model import evaluate, predict_one, train


def _generate(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate_data().to_csv(args.output, index=False, lineterminator="\n")
    print(f"Wrote {args.output}")


def _report(args: argparse.Namespace) -> None:
    data = load_data(args.data)
    x_train, x_test, y_train, y_test = split_data(data)
    search = train(x_train, y_train)
    model = search.best_estimator_
    metrics = evaluate(model, x_test, y_test)
    rules = export_text(model, feature_names=FEATURES, decimals=3)

    summary = {
        "samples": {"total": len(data), "train": len(x_train), "test": len(x_test)},
        "best_params": search.best_params_,
        "cross_validation_f1": float(search.best_score_),
        "tree": {"depth": int(model.get_depth()), "leaves": int(model.get_n_leaves())},
        "test": metrics,
        "rules": rules.splitlines(),
    }
    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    (args.results / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    plots.save_samples(data, args.figures / "samples.png")
    plots.save_decision_regions(model, x_test, y_test, args.figures / "decision-regions.png")
    plots.save_confusion_matrix(metrics["confusion_matrix"], args.figures / "confusion-matrix.png")

    print(rules)
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"{name:<10}{metrics[name]:.4f}")


def _predict(args: argparse.Namespace) -> None:
    x_train, _, y_train, _ = split_data(load_data(args.data))
    model = train(x_train, y_train).best_estimator_
    print(predict_one(model, args.energy, args.variation))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="seismic-events", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/seismic_activity.csv"))
    commands = parser.add_subparsers(required=True)

    report = commands.add_parser("report", help="train, evaluate and write metrics and figures")
    report.add_argument("--results", type=Path, default=Path("results"))
    report.add_argument("--figures", type=Path, default=Path("docs/figures"))
    report.set_defaults(run=_report)

    predict = commands.add_parser("predict", help="classify one sample")
    predict.add_argument("--energy", type=float, required=True)
    predict.add_argument("--variation", type=float, required=True)
    predict.set_defaults(run=_predict)

    generate = commands.add_parser("generate", help="rebuild the dataset from its formula")
    generate.add_argument("--output", type=Path, required=True)
    generate.set_defaults(run=_generate)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
