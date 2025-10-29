best:
  metric_name: log_loss
  cv_mean: 0.387466
  ci_95: [0.381398, 0.393535]
  approach: "Word + char TF-IDF logistic regression (C=5)"
  updated_at: 2025-10-29T15:06:48Z
next_actions:
  - "Run LightGBM on TF-IDF features to evaluate tree-based performance."
  - "Inspect fold-level misclassifications to guide feature refinements."
