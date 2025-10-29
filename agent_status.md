best:
  metric_name: log_loss
  cv_mean: 0.382647
  ci_95: [0.376434, 0.388861]
  approach: "Word + char TF-IDF logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T21:42:23Z
next_actions:
  - "Validate C=7 balanced logistic across seeds {123,456} to confirm lift over prior best."
  - "Re-run char vocabulary expansion with per-class token pruning to stabilise gains without overfitting."
  - "Revisit dimensionality reduction with tuned component counts / scaling after diagnosing current SVD collapse."
