
# FennOmix.MHC Documentation
![Versions](https://img.shields.io/badge/python-3.10_%7C_3.11-brightgreen)
![License](https://img.shields.io/badge/License-Apache-brightgreen)
![Docs](https://readthedocs.org/projects/fennomixmhc/badge/?version=latest)
![Github](https://img.shields.io/github/stars/fennomix/fennomix.mhc?style=social)

## Features
- Peptide retrieval / prediction for given HLA (MHC) alleles.
- HLA allele retrieval for a given peptide.
- Peptide clustering analysis.
- HLA clustering analysis.

## Cite FennOmix.MHC
> **Building FennOmix-MHC for peptide-HLA representation learning and shared epitope discovery**<br>

```{toctree}
:caption: Development
:hidden:

api_docs
```

## Installation

Use Python 3.10 or 3.11 (`>=3.10,<3.12`); Python 3.12 is not supported.
Install the author-supplied candidate wheel:

```bash
python -m pip install ./fennomix_mhc-0.1.0rc1-py3-none-any.whl
```

After author-approved branch publication, source installation is:

```bash
python -m pip install 'git+https://github.com/FennOmix/FennOmix.MHC.git@release/fennomix-mhc-submission-2026-12'
```

The branch and fixed model Release are not yet published. The repository's
`INSTALLATION_AND_SMOKE_TEST.md` gives local and post-publication instructions.
See [model distribution](model_distribution.md) for the four pinned assets, ESM2,
offline mode, background input and trusted-pickle boundaries.

## Command line interface

After installation the `fennomix-mhc` command exposes several sub-commands.  The examples below assume your peptide or protein sequences are stored in FASTA or tabular files.

### Embed MHC proteins

```bash
fennomix-mhc embed-proteins --fasta my_hla.fasta --out-folder ./output
```

### Embed peptides

```bash
fennomix-mhc embed-peptides --peptide-file peptides.tsv --out-folder ./output
```

### Predict epitopes for MHC alleles

```bash
fennomix-mhc predict-epitopes-for-mhc --peptide-file peptides.tsv \
    --alleles A02_01,B07_02 --out-folder ./output
```

### Predict MHC binders for given epitopes

```bash
fennomix-mhc predict-mhc-binders-for-epitopes --peptide-file peptides.tsv \
    --out-folder ./output
```

Additional commands `deconvolute-peptides` and `deconvolute-and-predict-peptides` are also available.

## Pipeline API

All functionality of the command line interface is available through the `fennomix_mhc.pipeline_api` module:

```python
from fennomix_mhc.pipeline_api import (
    embed_proteins,
    embed_peptides_from_file,
    predict_epitopes_for_mhc,
    predict_mhc_binders_for_epitopes,
)

# compute and save embeddings
embed_proteins("my_hla.fasta", "./output")
embed_peptides_from_file("peptides.tsv", "./output")

# run predictions using the saved files
predict_epitopes_for_mhc(
    "peptides.tsv",
    ["A02_01"],
    "./output",
)
```

## Optional downstream classifier

The existing `pipeline_api.train_binding_classifier()` API and
`train-binding-classifier` CLI train a supervised classifier with fixed encoder
features by default and explicitly selected encoder fine-tuning when requested.
The separate `pipeline_api.predict_binding_classifier()` API and
`predict-binding-classifier` CLI perform checkpoint scoring. The formal classifier
requires peptide, HLA and both flank contexts; missing context is rejected rather
than selecting another mode. See the repository README for custom flank names and
the explicit confirmed-boundary policy.

These optional training/inference interfaces do not replace the default pretrained
distance/rank prediction workflow. Existing Figure 4 utilities are retained in
`research/scripts/`. A complete independent contrastive encoder pretraining pipeline
and an additional standalone classifier-training script are outside this release scope.
