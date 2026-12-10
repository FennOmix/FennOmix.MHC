# Model distribution and dependencies

The proposed model tag is `v0.1.0-rc1`, not yet published. No Release, tag or asset
has been created remotely by this preflight. Do not use `latest` for paper models.

The future Release contains exactly four scientific assets:

| Filename | Role |
|---|---|
| mhc_model_v20240819.pt | Original HLA encoder |
| pept_model_v20240819.pt | Original peptide encoder |
| mhc_embeds_v20240819.pkl | Fixed HLA library; preserve all 16,454 rows |
| binding_classifier.pt | Best accuracy classifier, not historical speed model |

Packaged `constants/asset_checksums.json` pins all four SHA256 values;
`constants/model_release.json` records roles and byte sizes. Final staged manifest
will bind the tested candidate commit to these assets. Author approval of model
licensing and public distribution remains required; the software Apache-2.0
license is not treated as automatic legal clearance for every learned asset.

`download-models` fetches/checks all four resources. Original API/CLI signatures are
retained. The classifier loads only peptide/library assets plus its checkpoint;
fixed-library inference does not need ESM2 or a background proteome. Bad managed
cache checksums/sizes fail before deserialization and are not overwritten silently.
External user-trained checkpoints remain supported through explicit paths. Only
load pickle embedding libraries from trusted sources; hashes provide integrity,
not a pickle sandbox.

## External ESM2

New full-sequence HLA encoding uses `fair-esm==2.0.0` and upstream
`esm2_t12_35M_UR50D` plus its contact-regression cache. ESM2 files are not included
in our four-asset Release. The two cache hashes pin the bytes tested locally;
they are not claimed to be an upstream signed checksum or a server-cache identity
proof. The upstream source [license](https://github.com/Biohub/esm-archive/blob/main/LICENSE)
is MIT; retain upstream notices and consult the
[upstream model documentation](https://github.com/Biohub/esm-archive/blob/main/README.md)
for model terms and attribution. We do not infer independent weight redistribution
rights from a software-license label or rehost these third-party files.

The package validates/downloads those cache files from their upstream URLs with
normal HTTPS. Offline mode requires the verified cache to exist. Install `fair-esm`,
not the separate `esm` (ESM3) distribution that shares its import namespace.

## Background and optional models

Legacy rank/retrieval APIs need a reference background FASTA supplied by the user.
Use `FENNOMIX_MHC_BACKGROUND_FASTA` or the historical cache `background.fasta`.
No background proteome or private dataset is placed in GitHub Release staging.
`examples/smoke_background.fasta` is synthetic, for installation tests only; it
cannot validate published rank calibration or scientific performance thresholds.

Pseudo-sequence models are not formal release assets and require trusted local
files until separately approved/verified. Centroid-based peptide deconvolution
is a different existing workflow and is tested without pseudo-sequence weights.
