import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

try:
    from .feature_extractors import LexicalCueTransformer
except ImportError:  # pragma: no cover
    from feature_extractors import LexicalCueTransformer

DATA_DIR = Path("data")
DEFAULT_SEED = 42


@dataclass
class FoldResult:
    fold: int
    random_state: int
    log_loss: float
    fit_time_s: float
    repeat: int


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
    oof_predictions_path: Optional[str] = None
    fold_metrics_path: Optional[str] = None


def load_data() -> pd.DataFrame:
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing training data at {train_path}")
    df = pd.read_csv(train_path)
    if "text" not in df.columns or "author" not in df.columns:
        raise ValueError("train.csv must contain 'text' and 'author' columns")
    return df


def make_vectorizer(config: Dict) -> BaseEstimator:
    cfg = dict(config)
    svd_cfg = cfg.pop("svd", None)
    scaler_cfg = cfg.pop("svd_scaler", None)

    parts = []
    if cfg.get("word"):
        word_cfg = cfg["word"]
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
    if cfg.get("char"):
        char_cfg = cfg["char"]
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
    if cfg.get("lexical"):
        lexical_cfg = cfg["lexical"]
        parts.append(
            (
                "lexical",
                LexicalCueTransformer(**lexical_cfg),
            )
        )
    if not parts:
        raise ValueError("Vectorizer config must include at least one of 'word' or 'char'")
    base_vectorizer: BaseEstimator
    if len(parts) == 1:
        base_vectorizer = parts[0][1]
    else:
        base_vectorizer = FeatureUnion(parts)

    if svd_cfg:
        svd_defaults = {
            "n_components": 128,
            "random_state": DEFAULT_SEED,
        }
        svd_defaults.update(svd_cfg)
        svd = TruncatedSVD(**svd_defaults)
        steps = [("features", base_vectorizer), ("svd", svd)]
        if scaler_cfg is not None:
            scaler_defaults = {
                "with_mean": True,
                "with_std": True,
            }
            scaler_defaults.update(scaler_cfg)
            scaler = StandardScaler(**scaler_defaults)
            steps.append(("svd_scaler", scaler))
        return Pipeline(steps)

    return base_vectorizer


def make_model(config: Dict) -> BaseEstimator:
    cfg = dict(config)
    model_type = cfg.pop("type", "logistic_regression")
    reserved_keys = {"n_splits", "cv_random_state", "cv_repeats", "seeds"}
    for key in reserved_keys:
        cfg.pop(key, None)

    if model_type == "logistic_regression":
        defaults = {
            "penalty": "l2",
            "C": 4.0,
            "fit_intercept": True,
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": None,
            "n_jobs": None,
            "random_state": cfg.get("random_state", DEFAULT_SEED),
        }
        defaults.update(cfg)
        return LogisticRegression(**defaults)

    if model_type == "lightgbm":
        defaults = {
            "objective": "multiclass",
            "learning_rate": 0.1,
            "n_estimators": 200,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 1.0,
            "subsample_freq": 0,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "n_jobs": -1,
            "random_state": cfg.get("random_state", DEFAULT_SEED),
        }
        defaults.update(cfg)
        return LGBMClassifier(**defaults)

    raise ValueError(f"Unsupported model type '{model_type}'")


def run_cv_pipeline(
    texts: pd.Series,
    labels: pd.Series,
    vectorizer_cfg: Dict,
    model_cfg: Dict,
    experiment_id: str,
    description: str,
    ids: Optional[pd.Series] = None,
    oof_dir: Optional[Path] = None,
) -> ExperimentResult:
    vectorizer = make_vectorizer(vectorizer_cfg)
    model = make_model(model_cfg)

    n_splits = model_cfg.get("n_splits", 5)
    cv_random_state = model_cfg.get("cv_random_state", model_cfg.get("random_state", DEFAULT_SEED))
    cv_repeats = model_cfg.get("cv_repeats", 1)
    if cv_repeats > 1:
        splitter = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=cv_repeats,
            random_state=cv_random_state,
        )
        fold_scheme = (
            f"RepeatedStratifiedKFold(n_splits={n_splits}, "
            f"n_repeats={cv_repeats}, random_state={cv_random_state})"
        )
    else:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=cv_random_state,
        )
        fold_scheme = (
            f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={cv_random_state})"
        )

    classes = np.sort(labels.unique())
    fold_results: List[FoldResult] = []
    total_fit_time = 0.0
    model_random_state = model_cfg.get("random_state", DEFAULT_SEED)
    if model_cfg.get("seeds") is not None:
        seeds = tuple(model_cfg.get("seeds"))
    else:
        seeds = tuple(sorted({model_random_state, cv_random_state}))

    if ids is not None:
        if len(ids) != len(texts):
            raise ValueError("ids length must match number of texts for OOF persistence.")
        ids_series = ids.reset_index(drop=True)
    else:
        ids_series = pd.Series(texts.index, name="row_index").reset_index(drop=True)
    oof_records: List[pd.DataFrame] = []

    for split_idx, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels)):
        if cv_repeats > 1:
            repeat_idx = split_idx // n_splits + 1
            fold_idx = split_idx % n_splits + 1
        else:
            repeat_idx = 1
            fold_idx = split_idx + 1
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
                random_state=cv_random_state,
                log_loss=float(fold_loss),
                fit_time_s=float(fit_time),
                repeat=repeat_idx,
            )
        )
        if oof_dir is not None:
            fold_df = pd.DataFrame(probas, columns=[f"proba_{cls}" for cls in classes])
            fold_df.insert(0, "true_author", labels.iloc[valid_idx].values)
            fold_df.insert(0, "id", ids_series.iloc[valid_idx].values)
            fold_df["repeat"] = repeat_idx
            fold_df["fold"] = fold_idx
            fold_df["cv_random_state"] = cv_random_state
            fold_df["model_random_state"] = model_random_state
            fold_df["split_index"] = split_idx + 1
            oof_records.append(fold_df)

    losses = np.array([fr.log_loss for fr in fold_results])
    cv_mean = float(losses.mean())
    cv_std = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
    ci_delta = 1.96 * cv_std / np.sqrt(len(losses)) if len(losses) > 1 else 0.0

    oof_predictions_path = None
    fold_metrics_path = None
    if oof_dir is not None:
        output_root = Path(oof_dir) / experiment_id
        output_root.mkdir(parents=True, exist_ok=True)

        oof_df = pd.concat(oof_records, ignore_index=True)
        oof_predictions_path = str((output_root / "oof_predictions.csv").resolve())
        oof_df.to_csv(oof_predictions_path, index=False)

        fold_metrics = pd.DataFrame(
            [
                {
                    "repeat": fr.repeat,
                    "fold": fr.fold,
                    "cv_random_state": fr.random_state,
                    "log_loss": fr.log_loss,
                    "fit_time_s": fr.fit_time_s,
                }
                for fr in fold_results
            ]
        )
        fold_metrics_path = str((output_root / "fold_metrics.csv").resolve())
        fold_metrics.to_csv(fold_metrics_path, index=False)

        metadata = {
            "experiment_id": experiment_id,
            "description": description,
            "classes": classes.tolist(),
            "vectorizer": vectorizer_cfg,
            "model": model_cfg,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        metadata_path = output_root / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))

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
        fold_scheme=fold_scheme,
        seeds=seeds,
        oof_predictions_path=oof_predictions_path,
        fold_metrics_path=fold_metrics_path,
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
            "type": "logistic_regression",
            "C": 4.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c4": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=4).",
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
            "type": "logistic_regression",
            "C": 4.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c6": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=6).",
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
            "type": "logistic_regression",
            "C": 6.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c6_balanced": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=6, class_weight=balanced).",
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
            "type": "logistic_regression",
            "C": 6.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=7, class_weight=balanced).",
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
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_cv123": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 123.",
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
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 123,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_cv456": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 456.",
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
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 456,
        },
    },
    "tfidf_word_char_logreg_c6_balanced_char80k": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2) TF-IDF with logistic regression (C=6, class_weight=balanced).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 6.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2) TF-IDF with logistic regression (C=7, class_weight=balanced).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_cv123": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 123.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 123,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_cv456": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 456.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 456,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_min_df3": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=3, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 3,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_rep2": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), 5x2 repeated StratifiedKFold.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_repeats": 2,
            "cv_random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_rep2_cv123": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), 5x2 repeated StratifiedKFold (cv_random_state=123).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_repeats": 2,
            "cv_random_state": 123,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_rep2_cv456": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), 5x2 repeated StratifiedKFold (cv_random_state=456).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_repeats": 2,
            "cv_random_state": 456,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_min_df3_rep2": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=3, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), 5x2 repeated StratifiedKFold.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 3,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_repeats": 2,
            "cv_random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_min_df4_rep2": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=4, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), 5x2 repeated StratifiedKFold.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 4,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_repeats": 2,
            "cv_random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_cv123": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 123.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 123,
        },
    },
    "tfidf_word_char_logreg_c7_balanced_char80k_prune_cv456": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams, max_features=80k, min_df=2, max_df=0.9) TF-IDF with logistic regression (C=7, class_weight=balanced), CV seed 456.",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 5),
                "max_features": 80000,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 7.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": DEFAULT_SEED,
            "cv_random_state": 456,
        },
    },
    "tfidf_word_char_lexical_logreg": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with engineered lexical cue features and logistic regression.",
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
            "lexical": {
                "cue_sets": [
                    {
                        "name": "hpl_mythos_density",
                        "tokens": [
                            "cthulhu",
                            "nameless",
                            "eldritch",
                            "azathoth",
                            "shoggoth",
                            "nyarlathotep",
                            "dagon",
                            "rlyeh",
                            "innsmouth",
                            "kadath",
                            "ulthar",
                            "carter",
                            "necronomicon",
                            "gibbering",
                            "cosmic",
                            "cyclopean",
                            "abyss",
                            "daemon",
                            "madness",
                            "monstrous",
                        ],
                        "mode": "density",
                    },
                    {
                        "name": "hpl_mythos_flag",
                        "tokens": [
                            "cthulhu",
                            "nameless",
                            "eldritch",
                            "azathoth",
                            "shoggoth",
                            "nyarlathotep",
                            "dagon",
                            "rlyeh",
                            "innsmouth",
                            "kadath",
                            "ulthar",
                            "carter",
                            "necronomicon",
                        ],
                        "mode": "binary",
                    },
                    {
                        "name": "eap_archaic_density",
                        "tokens": [
                            "upon",
                            "thy",
                            "thee",
                            "thou",
                            "quoth",
                            "hath",
                            "shalt",
                            "anon",
                            "oft",
                            "nay",
                            "whilst",
                            "ere",
                            "ye",
                            "verily",
                        ],
                        "mode": "density",
                    },
                    {
                        "name": "mws_feminine_density",
                        "tokens": [
                            "she",
                            "her",
                            "herself",
                            "mother",
                            "sister",
                            "daughter",
                            "love",
                            "feelings",
                            "affection",
                            "heart",
                            "spirit",
                        ],
                        "mode": "density",
                    },
                ],
                "lowercase": True,
                "smoothing": 1.0,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 5.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_svd128_logreg_c4": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF reduced to 128 SVD components with logistic regression (C=4).",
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
            "svd": {
                "n_components": 128,
                "random_state": DEFAULT_SEED,
            },
            "svd_scaler": {
                "with_mean": True,
                "with_std": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 4.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_svd256_logreg_c6_balanced": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF reduced to 256 SVD components with logistic regression (C=6, class_weight=balanced).",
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
            "svd": {
                "n_components": 256,
                "random_state": DEFAULT_SEED,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 6.0,
            "max_iter": 1200,
            "solver": "lbfgs",
            "class_weight": "balanced",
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
            "type": "logistic_regression",
            "C": 5.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": DEFAULT_SEED,
        },
    },
    "tfidf_word_char_lgbm": {
        "description": "Word (1-2 grams) + char_wb (3-5 grams) TF-IDF with LightGBM classifier.",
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
            "type": "lightgbm",
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 30,
            "feature_fraction": 0.5,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "reg_lambda": 1.0,
            "random_state": DEFAULT_SEED,
            "n_jobs": -1,
        },
    },
    "tfidf_word_lgbm": {
        "description": "Word-level TF-IDF (1-2 grams) with LightGBM classifier (ablation without char n-grams).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            }
        },
        "model": {
            "type": "lightgbm",
            "n_estimators": 300,
            "learning_rate": 0.07,
            "num_leaves": 47,
            "min_child_samples": 25,
            "feature_fraction": 0.6,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "reg_lambda": 0.5,
            "random_state": DEFAULT_SEED,
            "n_jobs": -1,
        },
    },
    "tfidf_word_char_logreg_char6": {
        "description": "Word (1-2 grams) + char_wb (3-6 grams) TF-IDF with logistic regression (C=3).",
        "vectorizer": {
            "word": {
                "ngram_range": (1, 2),
                "max_features": 40000,
                "min_df": 2,
                "sublinear_tf": True,
            },
            "char": {
                "ngram_range": (3, 6),
                "max_features": 80000,
                "min_df": 3,
                "sublinear_tf": True,
            },
        },
        "model": {
            "type": "logistic_regression",
            "C": 3.0,
            "max_iter": 1500,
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
    parser.add_argument(
        "--oof-dir",
        type=Path,
        help="Optional directory to persist out-of-fold predictions and fold metrics.",
    )
    args = parser.parse_args()

    config = EXPERIMENT_REGISTRY[args.experiment]
    data = load_data()
    texts = data["text"]
    labels = data["author"]
    ids = data["id"] if "id" in data.columns else pd.Series(range(len(data)))

    result = run_cv_pipeline(
        texts=texts,
        labels=labels,
        vectorizer_cfg=config["vectorizer"],
        model_cfg=config["model"],
        experiment_id=args.experiment,
        description=config["description"],
        ids=ids,
        oof_dir=args.oof_dir,
    )

    payload = format_dataclass(result)
    json_payload = json.dumps(payload, indent=2)
    print(json_payload)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_payload)


if __name__ == "__main__":
    main()
