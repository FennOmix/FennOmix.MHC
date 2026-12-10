"""Public, synthetic installation checks; no benchmark data or training needed."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", default="smoke_output")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--skip-full-hla",
        action="store_true",
        help="Skip the external ESM2/full HLA encoding check",
    )
    args = parser.parse_args()
    examples = Path(__file__).resolve().parent
    os.environ["FENNOMIX_MHC_MODEL_DIR"] = str(Path(args.model_dir).resolve())
    os.environ["FENNOMIX_MHC_BACKGROUND_FASTA"] = str(
        examples / "smoke_background.fasta"
    )
    if args.offline:
        os.environ["FENNOMIX_MHC_OFFLINE"] = "1"
    import pickle

    import faiss
    import numpy as np
    import pandas as pd
    import torch

    import fennomix_mhc
    from fennomix_mhc.binding_classifier import _build_allele_embedding_lookup
    from fennomix_mhc.mhc_binding_model import ModelSeqEncoder, embed_peptides
    from fennomix_mhc.model_assets import download_release_models
    from fennomix_mhc.pipeline_api import PretrainedModels, predict_binding_classifier

    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = download_release_models(args.model_dir, offline=args.offline)
    expected = json.loads((examples / "smoke_expected.json").read_text())
    output = out / "classifier_predictions.csv"
    predict_binding_classifier(
        examples / "smoke_pairs.csv",
        assets["binding_classifier.pt"],
        output,
        device="cpu",
        batch_size=2,
        embedding_batch_size=2,
    )
    df = pd.read_csv(output)
    assert df["classifier_supported"].tolist() == [True, True, True, False]
    actual_logits = df["classifier_logit"].iloc[:3].to_numpy()
    actual_probs = df["classifier_probability"].iloc[:3].to_numpy()
    np.testing.assert_allclose(
        actual_logits, expected["classifier_logits"], atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(
        actual_probs, expected["classifier_probabilities"], atol=1e-5, rtol=0
    )
    encoder = ModelSeqEncoder()
    encoder.load_state_dict(
        torch.load(
            assets["pept_model_v20240819.pt"], weights_only=True, map_location="cpu"
        )
    )
    encoder.eval()
    sequences = df["pep"].iloc[:3].tolist()
    peptide_embeddings = embed_peptides(encoder, sequences, device="cpu", batch_size=2)
    assert peptide_embeddings.shape == (3, 480)
    assert np.isfinite(peptide_embeddings).all()
    np.testing.assert_allclose(np.linalg.norm(peptide_embeddings, axis=1), 1, atol=2e-6)
    # Only the pinned, trusted Release library is deserialized here.
    with assets["mhc_embeds_v20240819.pkl"].open("rb") as f:
        library = pickle.load(f)
    assert len(library["protein_df"]) == 16454
    lookup = _build_allele_embedding_lookup(library["protein_df"], library["embeds"])
    hla = np.stack([lookup["A02_01"], lookup["B07_02"]])
    distances = np.linalg.norm(peptide_embeddings[:, None] - hla[None], axis=2)
    np.testing.assert_allclose(
        distances, expected["pretrained_distances"], atol=2e-5, rtol=0
    )
    index = faiss.IndexFlatL2(480)
    index.add(hla.astype(np.float32))
    squared, ids = index.search(peptide_embeddings, 2)
    np.testing.assert_allclose(
        squared, np.take_along_axis(distances**2, ids, axis=1), atol=3e-6, rtol=0
    )
    full_hla = "NOT_RUN (--skip-full-hla)"
    if not args.skip_full_hla:
        model = PretrainedModels(device="cpu")
        fasta = out / "example_hla.fasta"
        fasta.write_text(
            ">first_release_library_hla\n"
            + str(library["protein_df"].iloc[0]["sequence"])
            + "\n"
        )
        _, embedding = model.embed_proteins(str(fasta))
        assert embedding.shape == (1, 480) and np.isfinite(embedding).all()
        np.testing.assert_allclose(
            embedding[0], expected["full_hla_embedding"], atol=2e-5, rtol=0
        )
        full_hla = "PASS"
    summary = {
        "status": "PASS",
        "version": fennomix_mhc.__version__,
        "classifier_probability_max_abs_error": float(
            np.max(np.abs(actual_probs - expected["classifier_probabilities"]))
        ),
        "pretrained_distance_max_abs_error": float(
            np.max(np.abs(distances - expected["pretrained_distances"]))
        ),
        "full_hla_encoding": full_hla,
        "note": "Synthetic installation checks, not paper performance/rank calibration",
    }
    (out / "smoke_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
