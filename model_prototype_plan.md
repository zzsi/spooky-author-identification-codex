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
