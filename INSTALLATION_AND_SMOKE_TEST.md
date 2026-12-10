# Installation and smoke test

## Publication status

The candidate branch `release/fennomix-mhc-submission-2026-12` and proposed model
Release `v0.1.0-rc1` have **not been published by this preflight**. Remote clone and
download commands below are for use only after separate author approval. Before
publication, use the author-supplied candidate source ZIP, wheel and four verified
model files. No laboratory machine paths or benchmark datasets are required.

## 1. Candidate source and environment

After branch publication:

```bash
git clone --branch release/fennomix-mhc-submission-2026-12 --single-branch https://github.com/FennOmix/FennOmix.MHC.git
cd FennOmix.MHC
git rev-parse HEAD
```

Compare that SHA with `candidate_code_commit` in the author-supplied public
`MODEL_MANIFEST.json`. A future Release tag must point to that tested commit, not
silently to main. Before publication, extract the supplied candidate source ZIP
and run the following from its root instead.

Use Python 3.11; package metadata allows 3.10/3.11, not 3.12. Do not inherit existing
site-packages. On Windows replace `python3.11` with your Python 3.11 launcher and
activate using `.venv\Scripts\Activate.ps1`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements/constraints-cpu-py311.txt /path/to/fennomix_mhc-0.1.0rc1-py3-none-any.whl
# Alternatively install this exact source checkout, not default main:
# python -m pip install -c requirements/constraints-cpu-py311.txt .
python -m pip check
fennomix-mhc --version
fennomix-mhc --help
```

The CPU profile was tested on Windows Python 3.11; it is not a claim of completed
Linux, Python 3.10 or CUDA validation. GPU users must select an appropriate official
PyTorch build and record it separately. Do not install the distinct `esm` package;
this project uses `fair-esm==2.0.0`.

## 2. Fixed-version models

After the Release has actually been published:

```bash
export FENNOMIX_MHC_MODEL_DIR="$PWD/model_cache"
fennomix-mhc download-models --model-version v0.1.0-rc1 --model-dir "$FENNOMIX_MHC_MODEL_DIR"
```

This uses fixed URLs of the form
`https://github.com/FennOmix/FennOmix.MHC/releases/download/v0.1.0-rc1/<ASSET>`,
never `latest`. Before publication, copy the four author-supplied assets into the
same cache, then validate locally:

```bash
fennomix-mhc download-models --model-dir ./model_cache --offline
```

Files: `mhc_model_v20240819.pt`, `pept_model_v20240819.pt`,
`mhc_embeds_v20240819.pkl`, `binding_classifier.pt`.
`SHA256SUMS` and `MODEL_MANIFEST.json` accompany the staged release. Check on Linux
with `sha256sum -c SHA256SUMS`; the following cross-platform Python check works too
(run from the asset directory):

```python
import hashlib
from pathlib import Path
for line in Path("SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    h = hashlib.sha256()
    with open(name, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    assert h.hexdigest() == expected, name
print("SHA256 PASS")
```

Only load trusted pickle libraries. The cache reserves `binding_classifier.pt`
for the pinned best-accuracy checkpoint. An explicitly supplied custom checkpoint
outside that cache filename is still supported. The old speed model is a separate
artifact and is not part of the four formal assets.

## 3. Encoding, classifier and retrieval smoke

`examples/smoke_pairs.csv` contains three supported synthetic demonstration pairs
and one deliberately unsupported allele. Its columns are `mhc,pep,left,right`.
The formal classifier requires both flank columns and non-missing context;
explicitly select `predict-binding-classifier` or its API to use it. Custom column
names override checkpoint defaults. Empty context is rejected unless
`--allow-empty-boundary-flanks` (API: `allow_empty_boundary_flanks=True`) explicitly
confirms protein-boundary context; this retains legacy empty-sequence processing
with a warning, not a new padding policy. Do not use it to replace unknown context.
The original distance/rank commands remain independent and require no flanks.

```bash
# Local/offline test; full HLA test additionally needs the upstream ESM2 cache.
python examples/smoke_test.py --model-dir ./model_cache --offline --out-dir ./smoke_output
# If the upstream ESM2 cache is not present yet, test the fixed-library path first:
python examples/smoke_test.py --model-dir ./model_cache --offline --skip-full-hla --out-dir ./smoke_output
```

To obtain ESM2 online through its upstream source, run without `--offline`; this
does not rehost ESM2 as a FennOmix Release asset. Full HLA encoding uses the original
HLA encoder on ESM2 features. See `docs/model_distribution.md` for upstream notices.

The script validates four model hashes, loads the best classifier, embeds three
peptides, checks fixed-library distances and FAISS squared-L2 ordering, and, unless
skipped, encodes a full HLA sequence from the pinned library. It uses the explicitly
synthetic `examples/smoke_background.fasta` only to satisfy the legacy API's
background input requirement. This does not test published rank calibration.

Expected classifier fields include `classifier_status`, `classifier_supported`,
`classifier_logit`, `classifier_probability`. Row order is retained; unsupported
rows have no numeric score. Probability is sigmoid(logit), not binding affinity or
embedding distance. Smaller embedding distance means closer representations;
FAISS IndexFlatL2 returns squared Euclidean distance.

`examples/smoke_expected.json` contains real outputs generated with the previously
verified Phase2 baseline, not invented scores. Acceptance tolerances are absolute,
with rtol=0: logit 1e-4, probability 1e-5, pretrained distance/HLA vector 2e-5,
FAISS-vs-squared-distance 3e-6. Expected output is `status: PASS`; any skipped full
HLA check is printed as NOT_RUN, not PASS. Inspect `smoke_output/smoke_results.json`.

## 4. Troubleshooting

- 404 from the candidate asset URL before publication is expected: the Release is
  not live. Use approved local files, not an unpinned or unrelated checkpoint.
- A cache SHA/size mismatch stops loading. Preserve and inspect the bad file before
  replacing it with a verified copy; no corrupt file is silently treated as valid.
- Offline missing files fail explicitly. Populate the four-model cache first;
  full HLA encoding also needs both pinned ESM2 cache files.
- Do not install both `esm` and `fair-esm` into the same environment. Recreate a
  clean environment if the wrong namespace was installed.
- Fixed-library classifier inference needs the original peptide weight/library
  even when the classifier checkpoint contains fine-tuned encoder states.
- Legacy rank/retrieval APIs require a chosen biological background FASTA for
  meaningful ranks. The synthetic smoke fixture is not a substitute.
- Record Python/package/device versions if numeric differences exceed tolerance;
  do not alter expected values merely to make a failing test pass.

No model training, EndNote, Word or laboratory server access is required for these
installation checks. Remote branch publication and model upload require separate
author approval; prerelease assets in a public repository are not private.
