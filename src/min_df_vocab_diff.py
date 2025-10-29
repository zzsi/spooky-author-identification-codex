"""
Utilities for comparing character n-gram vocabularies across different min_df thresholds.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

DATA_DIR = Path("data")


@dataclass
class VocabStats:
    min_df: int
    vocabulary: np.ndarray
    doc_counts: pd.DataFrame


def load_dataset() -> pd.DataFrame:
    path = DATA_DIR / "train.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected training data at {path}")
    df = pd.read_csv(path)
    missing = {"text", "author"} - set(df.columns)
    if missing:
        raise ValueError(f"train.csv missing required columns: {', '.join(sorted(missing))}")
    return df


def compute_vocab_stats(df: pd.DataFrame, min_df: int) -> VocabStats:
    vectorizer = CountVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=80000,
        min_df=min_df,
        max_df=0.9,
        dtype=np.uint16,
    )
    matrix = vectorizer.fit_transform(df["text"])
    vocab = vectorizer.get_feature_names_out()
    binary = matrix.sign()
    doc_counts_total = np.asarray(binary.sum(axis=0)).ravel().astype(np.int32)

    doc_counts = pd.DataFrame(
        {
            "ngram": vocab,
            "doc_count_total": doc_counts_total,
            "doc_ratio_total": doc_counts_total / len(df),
        }
    )

    for author in sorted(df["author"].unique()):
        author_mask = df["author"] == author
        author_matrix = vectorizer.transform(df.loc[author_mask, "text"]).sign()
        counts = np.asarray(author_matrix.sum(axis=0)).ravel().astype(np.int32)
        doc_counts[f"doc_count_{author}"] = counts
        doc_counts[f"doc_ratio_{author}"] = counts / author_mask.sum()

    return VocabStats(min_df=min_df, vocabulary=vocab, doc_counts=doc_counts)


def summarise_diffs(base: VocabStats, raised: VocabStats) -> pd.DataFrame:
    raised_vocab = set(raised.vocabulary.tolist())
    removed = base.doc_counts[~base.doc_counts["ngram"].isin(raised_vocab)].copy()
    if removed.empty:
        return removed

    author_ratio_cols = [c for c in removed.columns if c.startswith("doc_ratio_") and c != "doc_ratio_total"]
    removed["author_range"] = removed[author_ratio_cols].max(axis=1) - removed[author_ratio_cols].min(axis=1)
    removed["top_author"] = removed.apply(
        lambda row: max(
            ((col.replace("doc_ratio_", ""), row[col]) for col in author_ratio_cols),
            key=lambda item: item[1],
        )[0],
        axis=1,
    )
    removed.sort_values(["doc_count_total", "author_range"], ascending=[False, False], inplace=True)
    return removed


def write_markdown(summary: pd.DataFrame, output_path: Path, base_min_df: int, raised_min_df: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# Char vocabulary diff: min_df={base_min_df} → min_df={raised_min_df}",
        "",
        f"Tokens removed when raising `min_df` from **{base_min_df}** to **{raised_min_df}** under `max_df=0.9`.",
        "",
    ]
    if summary.empty:
        header.append("No tokens were pruned by the higher threshold.")
        output_path.write_text("\n".join(header))
        return

    display_cols = [
        "ngram",
        "doc_count_total",
        "doc_ratio_total",
        "top_author",
        "author_range",
        "doc_ratio_EAP",
        "doc_ratio_HPL",
        "doc_ratio_MWS",
    ]
    available_cols = [col for col in display_cols if col in summary.columns]
    top_rows = summary[available_cols].head(40)
    csv_table = top_rows.to_csv(index=False)
    header.append("```csv")
    header.append(csv_table.strip())
    header.append("```")
    output_path.write_text("\n".join(header))


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare vocabularies for different min_df thresholds.")
    parser.add_argument("--base-min-df", type=int, default=2, help="Lower min_df threshold (default: 2).")
    parser.add_argument("--raised-min-df", type=int, default=3, help="Higher min_df threshold to compare against (default: 3).")
    parser.add_argument("--output", type=Path, required=True, help="Markdown file to write the summary.")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if args.raised_min_df <= args.base_min_df:
        raise ValueError("raised_min_df must be greater than base_min_df.")

    df = load_dataset()
    base_stats = compute_vocab_stats(df, args.base_min_df)
    raised_stats = compute_vocab_stats(df, args.raised_min_df)
    summary = summarise_diffs(base_stats, raised_stats)
    write_markdown(summary, args.output, args.base_min_df, args.raised_min_df)


if __name__ == "__main__":
    main()
