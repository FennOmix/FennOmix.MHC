# Optional research utilities

These scripts are not runtime imports and do not ship benchmark data or weights.
Install optional plotting/evaluation dependencies as required by each script.
The source decisions CSV records their verified pre-integration hashes.

- `scripts/benchmark_*`, patient-panel construction and speed comparison: historical
  Figure4c protocol. It uses a different checkpoint from the best accuracy model.
- `scripts/evaluate_binding_classifier_predictions.py`: sklearn per-allele AP/AUROC.
- Fixed validation export, balanced sampling and summarization: Figure4d protocol.
- `scripts/validation_tuned_ensemble.py`: tune on validation only, not test labels.

Example (Linux, do not run on the full dataset as part of installation):

```bash
DATA_ROOT=/path/to/benchmark GPU=0 bash research/scripts/run_learning_curve_balanced.sh
```

`DATA_ROOT` contains `Datasets/learning_curve/el_train_pool.csv`,
`Datasets/learning_curve/el_val_fixed.csv` and `Datasets/el_test.csv` by default;
the original dataset-specific variables can override these locations. No private
server path is required. Default tests may train a tiny head on synthetic tensors;
they never launch paper-scale training or use the benchmark training datasets.

Sampling seeds do not establish control of all training randomness. The current
training validation AP/AUROC functions retain the historical tied-score behavior;
do not use this release to silently recalculate archived paper results. A future
scientific metric correction requires a separately reviewed change and new results.
