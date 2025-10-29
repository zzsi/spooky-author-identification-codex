import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_DIR = Path("data")
DEFAULT_SEED = 42


@dataclass
class FoldResult:
    fold: int
    random_state: int
    log_loss: float
    fit_time_s: float


@dataclass
class ExperimentResult:
    experiment_id: str
    description: str
    params: Dict
    fold_results: List[FoldResult]
    cv_mean: float
    cv_std: float
    ci_low: float
    ci_high: float
    fit_time_s: float
    metric_name: str = "log_loss"
    higher_is_better: bool = False
    fold_scheme: str = "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"
    seeds: Sequence[int] = (DEFAULT_SEED,)


def load_data() -> pd.DataFrame:
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing training data at {train_path}")
    df = pd.read_csv(train_path)
    if "text" not in df.columns or "author" not in df.columns:
        raise ValueError("train.csv must contain 'text' and 'author' columns")
    return df


def make_vectorizer(config: Dict) -> BaseEstimator:
    parts = []
    if config.get("word"):
        word_cfg = config["word"]
        parts.append(
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=tuple(word_cfg.get("ngram_range", (1, 1))),
                    max_features=word_cfg.get("max_features"),
                    min_df=word_cfg.get("min_df", 1),
                    sublinear_tf=word_cfg.get("sublinear_tf", False),
                    lowercase=word_cfg.get("lowercase", True),
                ),
            )
        )
    if config.get("char"):
        char_cfg = config["char"]
        parts.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=tuple(char_cfg.get("ngram_range", (3, 5))),
                    max_features=char_cfg.get("max_features"),
                    min_df=char_cfg.get("min_df", 1),
                    sublinear_tf=char_cfg.get("sublinear_tf", False),
                ),
            )
        )
    if not parts:
        raise ValueError("Vectorizer config must include at least one of 'word' or 'char'")
    if len(parts) == 1:
        return parts[0][1]
    return FeatureUnion(parts)


def run_cv_pipeline(
    texts: pd.Series,
    labels: pd.Series,
    vectorizer_cfg: Dict,
    model_cfg: Dict,
    experiment_id: str,
    description: str,
) -> ExperimentResult:
    vectorizer = make_vectorizer(vectorizer_cfg)
    model_kwargs = {
        "penalty": model_cfg.get("penalty", "l2"),
        "C": model_cfg.get("C", 4.0),
        "fit_intercept": True,
        "solver": model_cfg.get("solver", "lbfgs"),
        "max_iter": model_cfg.get("max_iter", 1000),
        "class_weight": model_cfg.get("class_weight"),
        "n_jobs": None,
        "random_state": model_cfg.get("random_state", DEFAULT_SEED),
    }
    if model_cfg.get("multi_class") is not None:
        model_kwargs["multi_class"] = model_cfg["multi_class"]
    model = LogisticRegression(**model_kwargs)

    skf = StratifiedKFold(
        n_splits=model_cfg.get("n_splits", 5),
        shuffle=True,
        random_state=model_cfg.get("random_state", DEFAULT_SEED),
    )

    classes = np.sort(labels.unique())
    fold_results: List[FoldResult] = []
    total_fit_time = 0.0

    for fold_idx, (train_idx, valid_idx) in enumerate(skf.split(texts, labels), start=1):
        pipeline = Pipeline(
            [("vectorizer", clone(vectorizer)), ("clf", clone(model))]
        )
        start_time = time.perf_counter()
        pipeline.fit(texts.iloc[train_idx], labels.iloc[train_idx])
        fit_time = time.perf_counter() - start_time
        total_fit_time += fit_time

        probas = pipeline.predict_proba(texts.iloc[valid_idx])
        fold_loss = log_loss(
            labels.iloc[valid_idx],
            probas,
            labels=classes,
        )
        fold_results.append(
            FoldResult(
                fold=fold_idx,
                random_state=model.random_state if hasattr(model, "random_state") else DEFAULT_SEED,
                log_loss=float(fold_loss),
                fit_time_s=float(fit_time),
            )
        )

    losses = np.array([fr.log_loss for fr in fold_results])
    cv_mean = float(losses.mean())
    cv_std = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
    ci_delta = 1.96 * cv_std / np.sqrt(len(losses)) if len(losses) > 1 else 0.0

    return ExperimentResult(
        experiment_id=experiment_id,
        description=description,
        params={
            "vectorizer": vectorizer_cfg,
            "model": model_cfg,
        },
        fold_results=fold_results,
        cv_mean=cv_mean,
        cv_std=cv_std,
        ci_low=cv_mean - ci_delta,
        ci_high=cv_mean + ci_delta,
        fit_time_s=total_fit_time,
    )


EXPERIMENT_REGISTRY = {
    "tfidf_word_logreg": {
        "description": "Word-level TF-IDF (1-2 grams) with multinomial logistic regression.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            }
        },
        "model": {
            "C": 4.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 60000,
                "min_df": 3,
                "sublinear_tf": True,
            },
        },
        "model": {
            "C": 5.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
}


def format_dataclass(obj):
    if isinstance(obj, list):
        return [format_dataclass(item) for item in obj]
    if hasattr(obj, "__dataclass_fields__"):
        data = asdict(obj)
        for key, value in data.items():
            data[key] = format_dataclass(value)
        return data
    return obj


def main():
    parser = argparse.ArgumentParser(description="Run predefined text classification experiments.")
    parser.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENT_REGISTRY.keys()),
        required=True,
        help="Experiment identifier to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write JSON results.",
    )
    args = parser.parse_args()

    config = EXPERIMENT_REGISTRY[args.experiment]
    data = load_data()
    texts = data["text"]
    labels = data["author"]

    result = run_cv_pipeline(
        texts=texts,
        labels=labels,
        vectorizer_cfg=config["vectorizer"],
        model_cfg=config["model"],
        experiment_id=args.experiment,
        description=config["description"],
    )

    payload = format_dataclass(result)
    json_payload = json.dumps(payload, indent=2)
    print(json_payload)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_payload)


if __name__ == "__main__":
    main()
