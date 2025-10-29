best:
  metric_name: log_loss
  cv_mean: 0.384519
  ci_95: [0.378191, 0.390847]
  approach: "Word + char TF-IDF logistic regression (C=6, class_weight=balanced)"
  updated_at: 2025-10-29T20:35:00Z
next_actions:
  - "Quantify truncated SVD (≈128 comps) + logistic regression to test low-rank TF-IDF representations."
  - "Refine engineered lexical cues using data-driven token selection from updated misclassification analysis."
  - "Probe higher-C regularization (C≈7-8) and alternative char n-gram caps to confirm optimum."
