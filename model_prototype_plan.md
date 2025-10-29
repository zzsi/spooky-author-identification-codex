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
