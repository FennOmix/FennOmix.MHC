# FennOmix-MHC

Pretrained HLA and peptide representation model for MHC class I peptide binding
prediction, with embedding-distance retrieval and a supervised binding classifier.

See the [online documentation](https://fennomix.mhc.readthedocs.io/en/latest) for
full API details and tutorials.

## Installation

This candidate supports Python **3.10 or 3.11** (`>=3.10,<3.12`); the clean
CPU acceptance environment uses Python 3.11. Python 3.12 is not supported.
For this candidate use the supplied wheel, not the older PyPI/default-main build:

```bash
python -m pip install ./fennomix_mhc-0.1.0rc1-py3-none-any.whl
```

After the candidate branch has been approved and pushed, source installation is:

```bash
python -m pip install 'git+https://github.com/FennOmix/FennOmix.MHC.git@release/fennomix-mhc-submission-2026-12'
```

The branch and `v0.1.0-rc1` Release are **not yet published**. Use local artifacts
until authorized publication. A tested CPU profile is in
`requirements/constraints-cpu-py311.txt`; see
`PROFESSOR_INSTALL_AND_SMOKE_TEST.md` for fixed-commit installation and verification.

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

### Downstream binding classifier

The classifier adds explicit peptide-HLA interaction features and optional left/right
flank embeddings. The confirmed best model uses separate peptide and flank encoders,
a fixed HLA embedding library, and an MLP with input 3362 and hidden layers 512/128.
Left and right flanks share one flank encoder. `classifier_probability` is the
sigmoid of `classifier_logit`, not an embedding distance or a calibrated binding
affinity. Unsupported rows remain in input order with missing scores and an
explicit status. A missing allele parsed as NaN retains the historical
`unsupported_allele` status; no imputation is performed.

```bash
fennomix-mhc predict-binding-classifier --dataset-path pairs.csv \
    --checkpoint-path /path/to/binding_classifier.pt --out-file predictions.csv \
    --device cpu --batch-size 512 --embedding-batch-size 512
fennomix-mhc train-binding-classifier --help
```

CSV columns default to `mhc,pep`; flank-enabled checkpoints also require `left,right`.
Training additionally requires binary `label`. Checkpoint column settings are
restored by the loader. See `examples/classifier_inference.py` and optional
`research/` utilities. No weights or benchmark datasets are included in Git or wheels.

### Explicit Model Cache and Offline Inference

Set these environment variables **before importing** the package or launching CLI:

```bash
export FENNOMIX_MHC_MODEL_DIR=/path/to/trusted/model_cache
export FENNOMIX_MHC_OFFLINE=1
```

PowerShell equivalents use `$env:FENNOMIX_MHC_MODEL_DIR='C:\path\to\model_cache'`
and `$env:FENNOMIX_MHC_OFFLINE='1'`. Without an override, the historical
`~/fennomix-mhc/foundation_model` cache remains the default. `FENNOMIX_MHC_HOME`
can override its parent directory. Package import and CLI help do not download models.

The standard classifier loader needs `pept_model_v20240819.pt` and
`mhc_embeds_v20240819.pkl` in the cache, in addition to the supplied classifier
checkpoint. They remain required even when the checkpoint stores fine-tuned
encoders. The full `PretrainedModels` API additionally loads `mhc_model_v20240819.pt`,
`background.fasta` and the fair-esm `esm2_t12_35M_UR50D` cache. Fixed-library
classifier inference does **not** require ESM2 or a background FASTA.

Known original encoder/library SHA256 values are shipped in
`fennomix_mhc/constants/asset_checksums.json`. Selected asset downloads use normal
HTTPS verification and atomic replacement; mismatched existing files fail without
overwriting. Missing offline files fail explicitly. Legacy pseudo-sequence and
background assets do not yet have independently verified release hashes and are
warned as unverified. Do not load pickle embedding libraries from untrusted sources.
`fennomix-mhc check` remains an explicit model-loading command, not an install test.

The recommended accuracy checkpoint SHA256 is
`0b0036054781900010cc967f2a76a81573a8ed4711f7e5d944a1fbfd51d0326e`.
The independent historical speed checkpoint SHA256 is
`089c7a1d65a0c5832bb44d1a1d4b69dfccec0c07709203130abfeb19fd619722`.
Do not substitute one for the other when reproducing the archived experiments.
The four formal models will use GitHub Releases at a fixed proposed tag:

```bash
# PENDING PUBLICATION: this remote command cannot succeed until assets are uploaded.
fennomix-mhc download-models --model-version v0.1.0-rc1 --model-dir ./model_cache
# Available now when the author supplies the four verified files locally:
fennomix-mhc download-models --model-dir ./model_cache --offline
```

The URL pattern is `https://github.com/FennOmix/FennOmix.MHC/releases/download/<TAG>/<ASSET>`.
`FENNOMIX_MHC_MODEL_VERSION` selects a fixed tag; `FENNOMIX_MHC_RELEASE_BASE_URL`
or the downloader's `base_url` can select a trusted HTTPS mirror. The packaged
hashes still apply; `latest` is rejected. This preflight creates no remote Release.
The managed cache's `binding_classifier.pt` is pinned to the best model; custom
trained classifiers must use an explicit path outside that reserved cache filename.

ESM2 remains an upstream `fair-esm` dependency with separately pinned tested cache
bytes; it is not rehosted in our Release. `PretrainedModels` additionally needs a
user-supplied calibration/background FASTA. Set `FENNOMIX_MHC_BACKGROUND_FASTA` or
provide `background.fasta` in the cache. No unknown-hash legacy resource is downloaded
automatically. `examples/smoke_background.fasta` is synthetic and only for installation
smoke testing, not reproduction of paper ranks or biological thresholds. Optional
pseudo-sequence assets are local-only until separately verified and approved.
See `docs/model_distribution.md` for dependencies and upstream notices.

### Tests and Compatibility Boundaries

```bash
pip install '.[tests]'
python -m pytest tests
python -m build
```

Default tests are offline CPU unit tests; historical model/CUDA tests require
`--run-model-tests` and the documented external assets. Use `fair-esm`, **not** the
separate `esm` (ESM3) distribution, which shares the import namespace and can break
ESM2 loading. Version `0.1.0rc1` and tag `v0.1.0-rc1` are local candidates awaiting
approval; version alone does not identify a candidate commit. The legacy `stable`
extra is not a validated cross-platform lock.

The original encoders, distance thresholds, normalization, calibration and FAISS
algorithms are unchanged. Euclidean peptide-HLA distance is distinct from FAISS
`IndexFlatL2` squared-L2 distance. Smaller values indicate closer embeddings. No
HLA-library rows are removed based on allele-name duplication. Centroid-based
pseudo-allele deconvolution is distinct from the optional pseudo-sequence models.
Historical validation metric tie handling is a known limitation, retained rather
than silently changing paper-training semantics; external per-allele evaluation
uses sklearn. See `SOURCE_DECISIONS.md` for provenance and exclusions.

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
