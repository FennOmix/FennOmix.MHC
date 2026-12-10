# Source decisions for the local release candidate

Base: public main b239f4433899b05a0a1c0b7cf03df07516fb87fe (fetch verified 2026-12-10).
The classifier/CLI/API source snapshot was captured from the server on 2026-12-10;
the nine installed-package files match server repository and local files byte-for-byte.
These uncommitted extensions are not represented by the base commit alone.
Historical training-time exact Git commit: UNKNOWN.

See research/source_decisions.csv for per-file pre-integration hashes and exclusions.
The original encoder/retriever implementations are unchanged from main. No HLA
library deduplication, model changes, metric changes, thresholds, normalization,
or historical result rewrites are part of this candidate.

Engineering deltas: packaging/license/direct dependencies, explicit model-cache
location and offline behavior, selective atomic downloads with normal TLS and
known checksums, safe tensor checkpoint loading, and opt-in model tests.
Figure4b best classifier, Figure4c historical speed classifier, and Figure4d
balanced runs remain separate artifacts. Their names follow the evidence bundle;
this is not a manuscript figure-number update.

The five-test server copy is not included in the runtime package. The expanded
14-test local copy is the canonical classifier unit suite. Pseudo-allele centroid
inference remains available through existing deconvolution APIs; it is not the
optional pseudo-sequence encoder asset group. Those assets are not revalidated here.

The hand-written validation AP/AUROC tie behavior remains a known historical risk;
it is documented, not silently changed under this engineering-only authorization.
