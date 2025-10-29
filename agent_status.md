best:
  metric_name: log_loss
  cv_mean: 0.381859
  ci_95: [0.375448, 0.388271]
  approach: "Word + char TF-IDF (char max_features=80k, min_df=2, max_df=0.9) logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T22:00:00Z
next_actions:
  - "Re-run the char-80k C=7 balanced logistic without max_df under seeds {42,123,456} to isolate whether the pruning toggle or random variance drives the 0.3819 result."
  - "Sweep char min_df/max_features combinations (e.g., min_df∈{2,3}, max_features∈{60k,80k}) with multi-seed CV to stabilise the feature vocabulary."
  - "Instrument the SVD pipeline with explained-variance logging and rerun a 192-component variant with/without scaling to reassess dimensionality reduction."
