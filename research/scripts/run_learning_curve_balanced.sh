#!/usr/bin/env bash
set -euo pipefail

# Balanced learning-curve runner:
# - supported alleles are filtered first
# - all retained alleles must have both positive and negative rows
# - sampling is capped per allele:
#     sampled_positive = min(available_positive, target_n)
#     sampled_negative = min(available_negative, 5 * sampled_positive)
#
# Default assumptions:
# - run on the remote Linux server
# - active environment already provides `fennomix-mhc`
# - updated scripts exist under:
#     research/scripts/
# - working directory:
#     $DATA_ROOT (set explicitly below)
#
# Usage:
#   bash run_learning_curve_balanced.sh
#   GPU=1 bash run_learning_curve_balanced.sh
#   TARGETS="10 100 1000" SEEDS="1 2 3" bash run_learning_curve_balanced.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${DATA_ROOT:?Set DATA_ROOT to your benchmark working directory}"

GPU="${GPU:-0}"
TRAIN_POOL="${TRAIN_POOL:-./Datasets/learning_curve/el_train_pool.csv}"
VAL_FIXED="${VAL_FIXED:-./Datasets/learning_curve/el_val_fixed.csv}"
TEST_CSV="${TEST_CSV:-./Datasets/el_test.csv}"

BAL_DIR="${BAL_DIR:-./Datasets/learning_curve/balanced_subsets}"
RUN_DIR="${RUN_DIR:-./curve_runs_balanced}"

TARGETS_STR="${TARGETS:-10 100 1000}"
SEEDS_STR="${SEEDS:-1 2 3}"

read -r -a TARGETS <<< "${TARGETS_STR}"
read -r -a SEEDS <<< "${SEEDS_STR}"

mkdir -p "${BAL_DIR}" "${RUN_DIR}"

echo "== Step 1: fixed retained allele set =="
python "${SCRIPT_DIR}"/sample_binding_train_subset_balanced.py \
  --train-pool-csv "${TRAIN_POOL}" \
  --out-csv "${BAL_DIR}/reference_n1000_seed1.csv" \
  --out-meta-json "${BAL_DIR}/reference_n1000_seed1.meta.json" \
  --out-retained-alleles-csv "${BAL_DIR}/retained_alleles.csv" \
  --positives-per-allele 1000 \
  --seed 1

run_eval() {
  local pred_csv="$1"
  local out_json="$2"
  local out_per_allele="$3"

  python "${SCRIPT_DIR}"/evaluate_binding_classifier_predictions.py \
    --predictions-csv "${pred_csv}" \
    --out-json "${out_json}" \
    --out-per-allele-csv "${out_per_allele}"
}

run_predict() {
  local ckpt="$1"
  local out_csv="$2"

  CUDA_VISIBLE_DEVICES="${GPU}" fennomix-mhc predict-binding-classifier \
    --dataset-path "${TEST_CSV}" \
    --checkpoint-path "${ckpt}" \
    --out-file "${out_csv}" \
    --device cuda \
    --batch-size 4096 \
    --embedding-batch-size 1024
}

run_pretrained() {
  local dataset_csv="$1"
  local tag="$2"
  local out_dir="${RUN_DIR}/pretrained_${tag}"

  mkdir -p "${out_dir}"

  CUDA_VISIBLE_DEVICES="${GPU}" fennomix-mhc train-binding-classifier \
    --dataset-path "${dataset_csv}" \
    --validation-dataset-path "${VAL_FIXED}" \
    --out-folder "${out_dir}" \
    --device cuda \
    --epochs 5 \
    --batch-size 1024 \
    --embedding-batch-size 1024 \
    --use-flanks \
    --left-flank-column left \
    --right-flank-column right \
    --separate-flank-encoder \
    --fine-tune-peptide-encoder \
    --fine-tune-flank-encoder \
    --pretrained-peptide-encoder-init \
    --pretrained-flank-encoder-init \
    --head-learning-rate 5e-4 \
    --peptide-encoder-learning-rate 1e-5 \
    --flank-encoder-learning-rate 1e-5 \
    --scheduler none \
    --early-stopping-patience 1 \
    --early-stopping-min-delta 1e-4

  run_predict \
    "${out_dir}/binding_classifier.pt" \
    "${out_dir}/el_test_with_classifier.csv"

  run_eval \
    "${out_dir}/el_test_with_classifier.csv" \
    "${out_dir}/el_test_metrics.json" \
    "${out_dir}/el_test_per_allele.csv"
}

run_scratch() {
  local dataset_csv="$1"
  local tag="$2"
  local out_dir="${RUN_DIR}/scratch_${tag}"

  mkdir -p "${out_dir}"

  CUDA_VISIBLE_DEVICES="${GPU}" fennomix-mhc train-binding-classifier \
    --dataset-path "${dataset_csv}" \
    --validation-dataset-path "${VAL_FIXED}" \
    --out-folder "${out_dir}" \
    --device cuda \
    --epochs 8 \
    --batch-size 1024 \
    --embedding-batch-size 1024 \
    --use-flanks \
    --left-flank-column left \
    --right-flank-column right \
    --separate-flank-encoder \
    --fine-tune-peptide-encoder \
    --fine-tune-flank-encoder \
    --random-init-peptide-encoder \
    --random-init-flank-encoder \
    --head-learning-rate 1e-3 \
    --peptide-encoder-learning-rate 1e-4 \
    --flank-encoder-learning-rate 1e-4 \
    --scheduler none \
    --early-stopping-patience 1 \
    --early-stopping-min-delta 1e-4

  run_predict \
    "${out_dir}/binding_classifier.pt" \
    "${out_dir}/el_test_with_classifier.csv"

  run_eval \
    "${out_dir}/el_test_with_classifier.csv" \
    "${out_dir}/el_test_metrics.json" \
    "${out_dir}/el_test_per_allele.csv"
}

for seed in "${SEEDS[@]}"; do
  for n in "${TARGETS[@]}"; do
    subset_csv="${BAL_DIR}/el_train_balanced_n${n}_seed${seed}.csv"
    meta_json="${BAL_DIR}/el_train_balanced_n${n}_seed${seed}.meta.json"

    echo "== Sampling balanced subset: n=${n}, seed=${seed} =="
    python "${SCRIPT_DIR}"/sample_binding_train_subset_balanced.py \
      --train-pool-csv "${TRAIN_POOL}" \
      --retained-alleles-csv "${BAL_DIR}/retained_alleles.csv" \
      --out-csv "${subset_csv}" \
      --out-meta-json "${meta_json}" \
      --positives-per-allele "${n}" \
      --seed "${seed}"

    echo "== Pretrained: n=${n}, seed=${seed} =="
    run_pretrained "${subset_csv}" "n${n}_seed${seed}"

    echo "== Scratch: n=${n}, seed=${seed} =="
    run_scratch "${subset_csv}" "n${n}_seed${seed}"
  done
done

echo "Done."
