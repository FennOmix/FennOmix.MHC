#!/bin/bash

ENV_NAME=${1:-mhc}

# Default CI exercises all public help without external assets or network.
if [ "${RUN_MODEL_TESTS:-0}" != "1" ]; then
  for cmd in check download-models embed-proteins embed-peptides predict-epitopes-for-mhc \
    predict-mhc-binders-for-epitopes deconvolute-peptides \
    deconvolute-and-predict-peptides train-binding-classifier predict-binding-classifier; do
    conda run -n "$ENV_NAME" --no-capture-output fennomix-mhc "$cmd" --help || exit 1
  done
  exit 0
fi

# Test cli
conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-proteins --fasta ./test_data/test_MHC_proteins.fasta --out-folder ./nogit
conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-peptides --peptide-file ./test_data/test_peptides.fasta --out-folder ./nogit
conda run -n $ENV_NAME --no-capture-output fennomix-mhc embed-peptides --peptide-file ./test_data/test_peptides.tsv --out-folder ./nogit
conda run -n $ENV_NAME --no-capture-output fennomix-mhc predict-epitopes-for-mhc --peptide-file ./test_data/test_peptides.tsv --alleles A02_01 --out-folder nogit
conda run -n $ENV_NAME --no-capture-output fennomix-mhc predict-mhc-binders-for-epitopes --peptide-file ./test_data/test_peptides.tsv --out-folder nogit
# conda run -n $ENV_NAME --no-capture-output fennomix-mhc deconvolute-peptides --peptide-file ./test_data/test_peptides.tsv --n-centroids 2 --out-folder nogit
