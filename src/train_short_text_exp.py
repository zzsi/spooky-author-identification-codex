"""Run short-text feature experiment."""

import json
import sys
from pathlib import Path

import pandas as pd

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from experiment_runner import run_cv_pipeline, format_dataclass

# Load config
config_path = Path("configs/short_text_exp1.json")
if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

with open(config_path) as f:
    config = json.load(f)

# Load data
print("Loading data...")
train_df = pd.read_csv("data/train.csv")
print(f"Train: {len(train_df)} samples")

# Run experiment
print(f"\nRunning experiment: {config['experiment_id']}")
print(f"Description: {config['description']}")
print(f"Config: {json.dumps(config['params'], indent=2)}")

result = run_cv_pipeline(
    texts=train_df["text"],
    labels=train_df["author"],
    vectorizer_cfg=config["params"]["vectorizer"],
    model_cfg=config["params"]["model"],
    experiment_id=config["experiment_id"],
    description=config["description"],
    ids=train_df["id"],
    oof_dir=Path("oof_predictions") / config["experiment_id"],
)

# Save results
output_path = Path("results") / f"{config['experiment_id']}.json"
output_path.parent.mkdir(parents=True, exist_ok=True)

payload = format_dataclass(result)
with open(output_path, "w") as f:
    json.dump(payload, f, indent=2)

print(f"\nResults saved to: {output_path}")
print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")
print(f"Experiment ID: {result.experiment_id}")
print(f"CV Mean: {result.cv_mean:.6f}")
print(f"CV Std: {result.cv_std:.6f}")
print(f"95% CI: [{result.ci_low:.6f}, {result.ci_high:.6f}]")
print(f"Total fit time: {result.fit_time_s:.2f}s")
print(f"\nFold results:")
for fr in result.fold_results:
    print(f"  Fold {fr.fold}: {fr.log_loss:.6f} ({fr.fit_time_s:.2f}s)")
