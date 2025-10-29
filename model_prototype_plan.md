## Iteration 2025-10-30 (OOF aggregation groundwork)

### Budget
- Overall wall-clock budget: 1.4 hours (≤45 minutes compute, remainder for instrumentation/analysis).
- Per-training-run timeout: 25 minutes (expect 35–40 minutes only for repeated CV capturing OOF dumps).
- Seeds: RepeatedStratifiedKFold with `cv_random_state∈{42,123,456}`, n_repeats=2; model seeds {42,123,456}.

### Hypotheses
1. **Persist OOF probabilities and fold metadata in the CV harness** — Adding structured dumps (probabilities + fold assignments) should take ≤30 minutes scripting and unlock downstream ensembling/diagnostics without affecting current metrics.
2. **Re-run the min_df=2 logistic pipeline with OOF capture for cv_random_state∈{42,123,456}** — Expect log-loss means to mirror prior runs (≈0.385–0.387) while producing aligned OOF files for aggregation; anticipate ≤40 minutes compute per repeated run.
3. **Average OOF probabilities across seeds for the min_df=2 model** — Combining the captured OOF dumps should reduce per-fold variance, targeting ≤0.0008 mean log-loss improvement on the blended holdout predictions with <15 minutes analysis.
4. **Blend min_df={2,3} OOF predictions (same seeds) to probe whitelist value** — Test whether simple averaging across pruned vocabularies nudges log loss downward (goal ≥0.0005 improvement) within 20 minutes of scripting/evaluation.

## Iteration 2025-10-30 (Repeated CV seed sweep + vocab diagnostics)

### Budget
- Overall wall-clock budget: 1.3 hours (≤40 minutes cumulative training, remainder for analysis/logging).
- Per-training-run timeout: 20 minutes (expect ~35 minutes per 5x2 repeated CV run including vectorizer fit).
- Seeds: RepeatedStratifiedKFold with `cv_random_state∈{42,123,456}`, n_repeats=2, n_splits=5.

### Hypotheses
1. **C=7 balanced logistic (char max_df=0.9, min_df=2) with 5x2 repeated CV, cv_random_state=123** — Validate whether the repeated mean remains near 0.385; expect ≤0.001 variance relative to the seed-42 baseline and ~35 minutes runtime.
2. **Same configuration with cv_random_state=456** — Confirm stability under a second alternate shuffle; anticipate comparable runtime and potentially highlight outlier folds if the mean drifts >0.0015.
3. **Char min_df vocabulary diff tooling** — Automate n-gram frequency diffs between min_df={2,3} under max_df=0.9 to identify high-signal shards for potential manual adjustments; target ≤20 minutes scripting and visualization prep.

## Iteration 2025-10-30 (Repeated CV + char min_df sweep)

### Budget
- Overall wall-clock budget: 1.4 hours (target ≤45 minutes compute + 20 minutes code/analysis).
- Per-training-run timeout: 20 minutes (expect ~25 minutes per 5x2 repeated CV run).
- Seeds: {42, 123, 456} aggregated via RepeatedStratifiedKFold (n_repeats=2).

### Hypotheses
1. **Harness upgrade with RepeatedStratifiedKFold support** — Extend the CV runner to accept `cv_repeats` so repeated 5-fold averages are turnkey; expect ≤20 minutes implementation + smoke tests and reduced variance in downstream logs.
2. **C=7 balanced logistic (char max_df=0.9, min_df=2) with 5x2 repeated CV** — Establish a stabilized baseline mean/CI leveraging two shuffles; anticipate log loss ≈0.382 ± tighter bounds than single-seed runs and ≤25 minutes compute.
3. **C=7 balanced logistic (char max_df=0.9, min_df=3) with 5x2 repeated CV** — Trim the noisiest char shards to test if slightly higher min_df yields ≤0.001 log-loss gain while keeping vocab manageable; ≈25 minutes compute.
4. **C=7 balanced logistic (char max_df=0.9, min_df=4) with 5x2 repeated CV** — Probe whether additional pruning harms performance; expect possible degradation (≤0.002) but clarifies sensitivity; ≈25 minutes compute.
5. **Char vocabulary diff diagnostics** — Script the n-gram frequency diffs between min_df∈{2,3,4} to highlight retained/removed cues for follow-up feature work; aim for ≤15 minutes scripting/analysis.

## Iteration 2025-10-30 (Char pruning seed study)

### Budget
- Overall wall-clock budget: 1.2 hours (target ≤45 minutes of active compute).
- Per-training-run timeout: 20 minutes (expect ~20 minutes per 5-fold CV run with the 80k char vocab).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **C=7 char80k balanced logistic (no max_df), CV seed 42** — Validate whether removing the max_df=0.9 filter hurts performance relative to the 0.3819 best; anticipate a slight log-loss increase (≥0.001) and ≤20 minutes runtime.
2. **C=7 char80k balanced logistic (no max_df), CV seed 123** — Check if the degradation persists under an alternate fold split; expect similar variance bounds and comparable compute cost (~20 minutes).
3. **C=7 char80k balanced logistic (no max_df), CV seed 456** — Confirm behaviour across a third CV seed to isolate random variance versus pruning effects; expect results within ±0.003 of the seed-42 run.

## Iteration 2025-10-29 (Char-pruned validation & diagnostics)

### Budget
- Overall wall-clock budget: 1.0 hours (target ≤40 minutes active compute).
- Per-training-run timeout: 20 minutes (expected <5 minutes per CV run).
- Seeds: {42, 123, 456} (focus on 123 and 456 this pass).

### Hypotheses
1. **Char-pruned C=7 logistic, CV seed 123** — Re-run the current best configuration with StratifiedKFold(random_state=123) to confirm the 0.3819 log-loss uplift persists; expect |Δ| ≤0.002 versus seed 42 and ≈20 minutes including vectorizer fit.
2. **Char-pruned C=7 logistic, CV seed 456** — Repeat with StratifiedKFold(random_state=456) as a second alternate fold check; anticipate similar runtime and variance bounds as the seed-123 run.
3. **Char max_df pruning analysis** — Contrast token frequency stats before/after max_df=0.9 pruning to surface high-impact retained vs dropped n-grams; aims to highlight follow-up feature tweaks within ~15 minutes of scripting.
4. **CV metadata instrumentation** — Patch the runner to emit the actual cv_random_state in the logged fold scheme/seeds so future variance studies stay unambiguous; quick (<15 minutes) quality-of-life gain without metric impact.

## Iteration 2025-10-29 (Seed validation & SVD refinement)

### Budget
- Overall wall-clock budget: 1.1 hours (aim to finish within 55 minutes of active compute).
- Per-training-run timeout: 18 minutes (prefer ≤15 minutes).
- Seeds: {42, 123, 456}.

### Hypotheses
1. **C=7 balanced logistic with CV seed 123** — Re-run the current best pipeline with StratifiedKFold(random_state=123) to verify the uplift persists under alternate folds; expect |Δ log-loss| ≤0.002 relative to seed 42 and ~18 minutes leveraging cached vectorizers.
2. **C=7 balanced logistic with CV seed 456** — Further robustness check on a second alternate fold split; anticipate similar variance bounds as seed 123 with ~18 minutes runtime.
3. **Char TF-IDF pruning (max_df=0.9, min_df=2, max_features=80k)** — Remove ubiquitous character shards while keeping the expanded vocabulary to stabilise gains; target ≥0.0005 log-loss reduction with ≈19 minutes compute.
4. **TF-IDF → TruncatedSVD (256 comps) + logistic (C=6)** — Increase the retained latent dimensions and drop scaling to avoid the prior collapse; expect ≤0.01 log-loss movement (ideally downward) with ~24 minutes including SVD fitting.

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
