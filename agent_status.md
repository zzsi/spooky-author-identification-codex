best:
  metric_name: log_loss
  cv_mean: 0.381859
  ci_95: [0.375448, 0.388271]
  approach: "Word + char TF-IDF (char max_features=80k, min_df=2, max_df=0.9) logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T22:00:00Z
next_actions:
  - "Aggregate OOF probabilities from the min_df={2,3} repeated-CV runs (seeds 42/123/456) and test whether simple averaging reduces log-loss variance."
  - "Translate the min_df 2→3 vocabulary diff into a targeted char whitelist and rerun repeated CV to recover HPL-heavy shards without overfitting."
  - "Extend the CV harness to persist per-fold predictions for downstream error analysis and ensembling experiments."
