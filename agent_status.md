best:
  metric_name: log_loss
  cv_mean: 0.387466
  ci_95: [0.381398, 0.393535]
  approach: "Word + char TF-IDF logistic regression (C=5)"
  updated_at: 2025-10-29T15:06:48Z
next_actions:
  - "Engineer HPL-vs-EAP lexical signals from misclassification log and re-evaluate logistic regression."
  - "Sweep logistic regularization (C around 4-8, optional class_weight='balanced') to quantify sensitivity."
  - "Test SVD-reduced TF-IDF features with LightGBM or linear models for interaction capture without heavy trees."
