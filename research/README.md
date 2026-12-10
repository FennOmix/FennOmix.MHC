# Optional research utilities

These scripts are not runtime imports and do not ship benchmark data or weights.
Install optional plotting/evaluation dependencies as required by each script.
The source decisions CSV records their verified pre-integration hashes.

The existing `scripts/run_learning_curve_balanced.sh` orchestrates supervised
classifier training through `fennomix-mhc train-binding-classifier`, with evaluation
and sampling handled by the scripts below. Core training remains implemented in
`binding_classifier.train_binding_classifier()` and exposed through the public
pipeline API and CLI. No additional standalone classifier-training script or
complete independent contrastive encoder pretraining pipeline is added here.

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

Research predictions use the same explicit classifier interface and its flank
validation. Historical files with empty context require review of whether those
cells really denote protein boundaries; research tools must not silently treat
unknown context as boundary information. The existing default distance/rank
prediction commands are separate and do not require flanks.

Sampling seeds do not establish control of all training randomness. The current
training validation AP/AUROC functions retain the historical tied-score behavior;
do not use this release to silently recalculate archived paper results. A future
scientific metric correction requires a separately reviewed change and new results.
