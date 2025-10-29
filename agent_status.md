best:
  metric_name: log_loss
  cv_mean: 0.376427
  ci_95: [0.367242, 0.385611]
  approach: "Uniform OOF ensemble of min_df=2 logistic seeds {42,123,456} plus min_df=3 seed 42 (equal weights)"
  updated_at: 2025-10-29T16:56:46Z
next_actions:
  - "Automate full-train refits for the ensemble components and produce averaged test-set predictions + submission scaffold."
  - "Capture 5x2 repeated OOF dumps for seeds {42,123,456} to quantify ensemble variance and unlock stacking."
  - "Use the min_df 2->3 vocabulary diff to design a char whitelist and retest the blended model."
