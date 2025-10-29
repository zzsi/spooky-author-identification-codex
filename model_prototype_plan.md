## Iteration 2025-10-30 (Dimensionality reduction & regularization follow-up)

### Budget
- Overall wall-clock budget: 1.25 hours (aim to finish within 1 hour).
- Per-training-run timeout: 18 minutes (prefer ≤12 minutes).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **TruncatedSVD (≈128 comps) + logistic regression (C tuned around 2–4)** — Compress TF-IDF to dense components to capture cross-token interactions while stabilizing LightGBM-style gains; expect ≤0.006 log-loss change (improve or degrade) with ~25 minutes including decomposition caching.
2. **Logistic high-C sweep (C∈{7,8}, class_weight∈{None,'balanced'})** — Confirm whether looser regularization continues to help or introduces overfitting; target ≥0.001 log-loss improvement if gains persist (≈20 minutes using cached vectorizers).
3. **Char n-gram cap adjustment (3–5 with max_features 80k, min_df 2)** — Test whether allowing denser char vocabulary without extending n-gram range recovers missed HPL cues; expect small (<0.003) movement, ~18 minutes per run.
4. **Hybrid TF-IDF + SVD residual features (concatenate 128-component SVD with top lexical cues)** — Gauge if combining dense semantic factors with curated cues reduces HPL↔EAP confusions (≈28 minutes end-to-end).

## Iteration 2025-10-29 (Lexical feature refinement)

### Budget
- Overall wall-clock budget: 1.5 hours.
- Per-training-run timeout: 20 minutes (prefer ≤12 minutes).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **Augment TF-IDF logistic with lexical ratio features (Lovecraft vs Poe cues)** — Incorporate targeted token frequency ratios sourced from misclassification review; expect ≤0.01 log-loss gain if cues resolve HPL↔EAP confusions (≈25 minutes including feature extraction + CV).  
2. **Logistic C sweep (C∈{4,5,6,7,8}, class_weight∈{None,'balanced'})** — Quantify regularization sensitivity to ensure current setting is near-optimal; target 0.002–0.005 log-loss improvement or confirmation of robustness (≈30 minutes across runs with reuse of cached matrices).  
3. **TF-IDF → TruncatedSVD (128 comps) + Logistic Regression** — Reduce sparsity while retaining interactions; may enable lower log loss if components capture style patterns (≈18 minutes per CV run).  
4. **Char n-gram 3–6 with feature capping (max_features≈400000) + logistic** — Test whether extending char window while trimming tails improves performance without overfitting (≈15 minutes per CV run).

## Iteration 2025-10-29 (LightGBM exploration)

### Budget
- Overall wall-clock budget: 1.5 hours.
- Per-training-run timeout: 20 minutes (target ≤10 minutes).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **Word+char TF-IDF → LightGBM (num_leaves≈63, feature_fraction=0.5)** — Expect tree boosting to capture token interactions logistic might miss; aim for ≥0.01 log-loss reduction if generalizes (≈10 minutes including CV).  
2. **Word-only TF-IDF → LightGBM (shallower, higher learning_rate)** — Gauges benefit of character n-grams for boosting while keeping training <8 minutes; serves as ablation.  
3. **Regularized logistic (C=3, char n-grams 3–6)** — Tests whether broader char spans with slightly stronger regularization improve generalization without much cost (≈12 minutes).  
4. **Repeat best logistic across seeds {42,123,456}** — Validates stability of claimed best score; expect ≤15 minutes using cached vectorizers if available.

## Iteration 2025-10-29

### Budget
- Overall wall-clock budget: 2 hours.
- Per-training-run timeout: 30 minutes (expect <5 minutes for planned models).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **Word TF-IDF + Logistic Regression (one-vs-rest)** — High likelihood of establishing a solid baseline on log loss with light compute (≈10 minutes including CV).  
2. **Word + Character TF-IDF with Logistic Regression** — Character n-grams should capture stylistic cues and reduce log loss versus words alone (≈15 minutes).  
3. **LightGBM on TF-IDF-weighted word counts** — Tree boosting on sparse features may deliver marginal gains; expect slower training but still within budget (≈20 minutes).  

### Notes
- Prioritise fast, easily reproducible baselines before exploring transformer embeddings.
- Defer ensemble ideas until at least one approach surpasses baseline confidently.
