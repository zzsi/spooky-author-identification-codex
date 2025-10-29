import argparse
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

DATA_DIR = Path("data")
DEFAULT_OOF_DIR = Path("var") / "oof"


def load_train_labels() -> pd.DataFrame:
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing train.csv at {train_path}")
    df = pd.read_csv(train_path, usecols=["id", "author"])
    df = df.rename(columns={"author": "true_author"})
    return df


def _aggregate_oof(df: pd.DataFrame, proba_cols: Sequence[str]) -> pd.DataFrame:
    grouped = df.groupby("id", sort=False)
    probas = grouped[proba_cols].mean().reset_index()
    probas["true_author"] = grouped["true_author"].first().values
    return probas[["id", "true_author", *proba_cols]]


def load_oof_predictions(oof_dir: Path, experiment_id: str) -> Tuple[pd.DataFrame, List[str]]:
    oof_path = oof_dir / experiment_id / "oof_predictions.csv"
    if not oof_path.exists():
        raise FileNotFoundError(f"OOF predictions not found for {experiment_id}: {oof_path}")
    df = pd.read_csv(oof_path)
    proba_cols = [col for col in df.columns if col.startswith("proba_")]
    if not proba_cols:
        raise ValueError(f"No probability columns found in {oof_path}")
    proba_cols = sorted(proba_cols)
    aggregated = _aggregate_oof(df, proba_cols)
    return aggregated, proba_cols


def compute_log_loss(df: pd.DataFrame, classes: Sequence[str]) -> float:
    proba_cols = [f"proba_{cls}" for cls in classes]
    missing = [col for col in proba_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing probability columns in dataframe: {missing}")
    y_true = df["true_author"]
    proba = df[proba_cols].to_numpy()
    return float(log_loss(y_true, proba, labels=list(classes)))


def merge_with_train(train_df: pd.DataFrame, oof_df: pd.DataFrame) -> pd.DataFrame:
    merged = train_df.merge(oof_df, on="id", how="left", validate="one_to_one")
    if merged["true_author_y"].isna().any():
        missing_ids = merged.loc[merged["true_author_y"].isna(), "id"].tolist()
        raise ValueError(f"OOF predictions missing for {len(missing_ids)} ids, e.g. {missing_ids[:5]}")
    merged = merged.rename(columns={"true_author_x": "true_author"})
    merged = merged.drop(columns=["true_author_y"])
    return merged


def average_predictions(dfs: List[pd.DataFrame], classes: Sequence[str], weights: np.ndarray) -> pd.DataFrame:
    base = dfs[0][["id", "true_author"]].copy()
    for cls in classes:
        base[f"proba_{cls}"] = 0.0
    for df, weight in zip(dfs, weights):
        for cls in classes:
            base[f"proba_{cls}"] += df[f"proba_{cls}"] * weight
    return base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate out-of-fold predictions across experiments and compute log loss."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        help="Experiment identifiers whose OOF predictions will be combined.",
    )
    parser.add_argument(
        "--weights",
        nargs="*",
        type=float,
        help="Optional weights for each experiment (must match number of experiments). Defaults to uniform.",
    )
    parser.add_argument(
        "--oof-dir",
        type=Path,
        default=DEFAULT_OOF_DIR,
        help=f"Directory containing experiment OOF outputs (default: {DEFAULT_OOF_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the averaged OOF predictions as CSV.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path to write a JSON summary of metrics.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_df = load_train_labels()

    oof_dir = args.oof_dir
    per_experiment = []
    proba_cols_reference: List[str] = []

    for exp in args.experiments:
        df, proba_cols = load_oof_predictions(oof_dir, exp)
        merged = merge_with_train(train_df, df)
        if not proba_cols_reference:
            proba_cols_reference = proba_cols
        elif proba_cols_reference != proba_cols:
            raise ValueError(
                f"Probability columns mismatch for {exp}: expected {proba_cols_reference}, got {proba_cols}"
            )
        per_experiment.append((exp, merged))

    classes = [col.removeprefix("proba_") for col in proba_cols_reference]

    weights = args.weights
    if weights is not None:
        if len(weights) != len(per_experiment):
            raise ValueError("Number of weights must match number of experiments.")
        weights = np.array(weights, dtype=float)
    else:
        weights = np.ones(len(per_experiment), dtype=float)
    if weights.sum() == 0:
        raise ValueError("Sum of weights must be non-zero.")
    weights = weights / weights.sum()

    ensemble_df = average_predictions(
        [df for _, df in per_experiment],
        classes=classes,
        weights=weights,
    )
    ensemble_log_loss = compute_log_loss(ensemble_df, classes)

    report = {
        "classes": classes,
        "experiments": [],
        "weights": weights.tolist(),
        "ensemble": {
            "log_loss": ensemble_log_loss,
            "num_models": len(per_experiment),
        },
    }

    for (exp, df), weight in zip(per_experiment, weights):
        score = compute_log_loss(df, classes)
        report["experiments"].append(
            {
                "experiment_id": exp,
                "log_loss": score,
                "weight": weight,
            }
        )

    print(json.dumps(report, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ensemble_df.to_csv(args.output, index=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
