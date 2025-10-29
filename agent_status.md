best:
  metric_name: log_loss
  cv_mean: 0.381859
  ci_95: [0.375448, 0.388271]
  approach: "Word + char TF-IDF (char max_features=80k, min_df=2, max_df=0.9) logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T22:00:00Z
next_actions:
  - "Validate the char-pruned C=7 balanced logistic under CV seeds {123,456} (and optionally 321) to confirm the observed gain."
  - "Inspect top retained vs filtered char n-grams after applying max_df=0.9 to guide per-class pruning refinements."
  - "Instrument the SVD pipeline with explained-variance logging and test intermediate component counts (e.g., 192) plus scaling options."
