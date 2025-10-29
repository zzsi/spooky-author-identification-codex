best:
  metric_name: log_loss
  cv_mean: 0.381859
  ci_95: [0.375448, 0.388271]
  approach: "Word + char TF-IDF (char max_features=80k, min_df=2, max_df=0.9) logistic regression (C=7, class_weight=balanced)"
  updated_at: 2025-10-29T22:00:00Z
next_actions:
  - "Run 5x2 RepeatedStratifiedKFold for cv_random_state∈{123,456} to confirm whether the 0.3853 baseline holds across alternate shuffles."
  - "Diff the char vocabularies for min_df∈{2,3,4} under max_df=0.9 to spot high-value n-grams getting pruned and shortlist manual adjustments."
  - "Assess whether averaging OOF probabilities from min_df={2,3} configurations reduces log-loss variance enough to beat the 0.3819 benchmark."
