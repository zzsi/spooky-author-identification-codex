best:
  metric_name: log_loss
  cv_mean: 0.381859
  ci_95: [0.375448, 0.388271]
  approach: "Word + char TF-IDF (char max_features=80k, min_df=2, max_df=0.9) logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T22:00:00Z
next_actions:
  - "Extend the CV harness to support RepeatedStratifiedKFold (≥2 repeats) so the C=7 balanced logistic scores can be averaged across seeds and variance tracked explicitly."
  - "Diff the char vocab produced by max_df=0.9 versus no max_df to confirm pruning impact and surface any high-frequency n-grams worth blacklisting manually."
  - "Run a focused sweep on char min_df∈{2,3,4} (max_features fixed at 80k) under C=7 balanced logistic with multi-seed CV to hunt for a more stable gain."
