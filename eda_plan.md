## Initial EDA Plan (2025-10-29)

1. Inspect class balance and basic text length statistics to guide CV strategy and feature scaling.
2. Review most common tokens/character n-grams per author to spot discriminative cues.
3. Check for missing or anomalous texts (empty strings, extremely long sentences) that may need preprocessing.
4. Derive fold-level misclassification snapshots for current best model to prioritize feature adjustments.

## Refresh 2025-10-29

1. Trace top HPL↔EAP misclassifications back to raw text snippets to annotate distinctive lexical markers.
2. Quantify per-author frequency of candidate cue tokens (e.g., `cthulhu`, `monstrous`, archaic contractions) to support engineered ratios.
3. Validate whether misclassified cases correlate with sentence length or punctuation density to inform feature scaling tweaks.
