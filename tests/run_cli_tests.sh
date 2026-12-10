#!/bin/bash

ENV_NAME=${1:-mhc}

_fennomix_cli_diagnostic() {
  local command_display cli_status
  printf -v command_display '%q ' "$@"
  command_display=${command_display% }
  printf 'CLI_TEST_BEGIN: %s\n' "$command_display"
  if "$@"; then
    cli_status=0
  else
    cli_status=$?
  fi
  printf 'CLI_TEST_END: %s, exit_code=%s\n' "$command_display" "$cli_status"
  if [ "$cli_status" -ne 0 ]; then
    printf 'CLI_TEST_FAILED: %s, exit_code=%s\n' "$command_display" "$cli_status" >&2
  fi
  return "$cli_status"
}

# Default CI exercises all public help without external assets or network.
if [ "${RUN_MODEL_TESTS:-0}" != "1" ]; then
  for cmd in check download-models embed-proteins embed-peptides predict-epitopes-for-mhc \
    predict-mhc-binders-for-epitopes deconvolute-peptides \
    deconvolute-and-predict-peptides train-binding-classifier predict-binding-classifier; do
    _fennomix_cli_diagnostic conda run -n "$ENV_NAME" --no-capture-output fennomix-mhc "$cmd" --help || exit 1
  done
  printf 'CLI_TESTS_COMPLETE: exit_code=0\n'
  exit 0
fi

# Test cli
_fennomix_cli_diagnostic conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-proteins --fasta ./test_data/test_MHC_proteins.fasta --out-folder ./nogit
_fennomix_cli_diagnostic conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-peptides --peptide-file ./test_data/test_peptides.fasta --out-folder ./nogit
_fennomix_cli_diagnostic conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-peptides --peptide-file ./test_data/test_peptides.tsv --out-folder ./nogit
_fennomix_cli_diagnostic conda run -n $ENV_NAME --no-capture-output fennomix-mhc predict-epitopes-for-mhc --peptide-file ./test_data/test_peptides.tsv --alleles A02_01 --out-folder nogit
_fennomix_cli_diagnostic conda run -n $ENV_NAME --no-capture-output fennomix-mhc predict-mhc-binders-for-epitopes --peptide-file ./test_data/test_peptides.tsv --out-folder nogit
# conda run -n $ENV_NAME --no-capture-output fennomix-mhc deconvolute-peptides --peptide-file ./test_data/test_peptides.tsv --n-centroids 2 --out-folder nogit
