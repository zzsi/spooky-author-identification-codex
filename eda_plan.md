## Initial EDA Plan (2025-10-29)

1. Inspect class balance and basic text length statistics to guide CV strategy and feature scaling.
2. Review most common tokens/character n-grams per author to spot discriminative cues.
3. Check for missing or anomalous texts (empty strings, extremely long sentences) that may need preprocessing.
4. Derive fold-level misclassification snapshots for current best model to prioritize feature adjustments.

## Refresh 2025-10-30 (min_df vocabulary diffs)

1. Generate comparative frequency tables for char n-grams retained vs removed when raising `min_df` from 2→3 under `max_df=0.9`.
2. Highlight top n-grams whose author-specific lift drops most when `min_df` increases to flag manual keep/drop candidates.
3. Summarise actionable findings (e.g., candidate whitelist chars) to feed into future feature engineering or ensembling.

## Refresh 2025-10-29

1. Trace top HPL↔EAP misclassifications back to raw text snippets to annotate distinctive lexical markers.
2. Quantify per-author frequency of candidate cue tokens (e.g., `cthulhu`, `monstrous`, archaic contractions) to support engineered ratios.
3. Validate whether misclassified cases correlate with sentence length or punctuation density to inform feature scaling tweaks.

## Refresh 2025-10-29 (evening)

1. Profile the expanded 80k char vocabulary to flag ubiquitous n-grams for pruning (global frequency vs author-specific lift).
2. Examine misclassified sentences under alternate CV seeds to spot recurring character fragments that should be kept or dropped.
3. Record explained-variance curves for SVD component counts (128–256) to guide dimensionality choices ahead of logistic experiments.

## Refresh 2025-10-29 (char pruning diagnostics)

1. Extract frequency and document coverage stats for char n-grams removed by the max_df=0.9 filter versus those retained to validate the threshold.
2. Contrast per-author lift for the top retained/pruned n-grams to identify candidates for targeted whitelist/blacklist adjustments.
3. Summarise notable tokens and their author affinities to feed into next lexical/feature engineering iteration.
