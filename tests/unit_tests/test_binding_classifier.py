import json

import numpy as np
import pandas as pd
import torch

from fennomix_mhc.binding_classifier import (
    IndexedBindingDataset,
    LoadedBindingClassifier,
    PairClassifierHead,
    PreparedBindingData,
    SequenceBindingDataset,
    _merge_hla_libraries,
    load_binding_dataframe,
    normalize_allele_name,
    predict_binding_classifier,
    stratified_train_val_split,
    train_binding_classifier,
)


def test_normalize_allele_name():
    assert normalize_allele_name("HLA-A*02:01") == "A02_01"
    assert normalize_allele_name("HLA-A01:01") == "A01_01"
    assert normalize_allele_name("B0702") == "B07_02"
    assert normalize_allele_name("C12_03") == "C12_03"


def test_load_binding_dataframe_filters_and_renames(tmp_path):
    csv_path = tmp_path / "pairs.csv"
    pd.DataFrame(
        [
            {"pep": "SIINFEKL", "mhc": "HLA-A*02:01", "label": 1},
            {"pep": "SHORT", "mhc": "HLA-A*02:01", "label": 0},
            {"pep": "ABCDEFGHIJKLMNOQ", "mhc": "HLA-A*02:01", "label": 1},
            {"pep": "LLFGYPVYV", "mhc": "HLA-B*07:02", "label": 0},
            {"pep": "INVALIDLBL", "mhc": "HLA-A*02:01", "label": 2},
        ]
    ).to_csv(csv_path, index=False)

    df = load_binding_dataframe(csv_path, min_peptide_length=8, max_peptide_length=15)

    assert list(df.columns) == ["sequence", "allele", "label"]
    assert df["allele"].tolist() == ["A02_01", "B07_02"]
    assert df["label"].tolist() == [1.0, 0.0]


def test_load_binding_dataframe_with_flanks(tmp_path):
    csv_path = tmp_path / "pairs_with_flanks.csv"
    pd.DataFrame(
        [
            {
                "pep": "SIINFEKL",
                "mhc": "HLA-A*02:01",
                "label": 1,
                "left": " aa ",
                "right": "cc",
            },
            {
                "pep": "LLFGYPVYV",
                "mhc": "HLA-B*07:02",
                "label": 0,
                "left": None,
                "right": "  gg ",
            },
        ]
    ).to_csv(csv_path, index=False)

    df = load_binding_dataframe(csv_path, use_flanks=True)

    assert list(df.columns) == [
        "sequence",
        "allele",
        "label",
        "left_flank",
        "right_flank",
    ]
    assert df["left_flank"].tolist() == ["AA", ""]
    assert df["right_flank"].tolist() == ["CC", "GG"]


def test_stratified_train_val_split_preserves_both_classes():
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    train_idx, val_idx = stratified_train_val_split(labels, validation_fraction=1 / 3)

    assert len(train_idx) + len(val_idx) == len(labels)
    assert set(labels[train_idx]) == {0.0, 1.0}
    assert set(labels[val_idx]) == {0.0, 1.0}


def test_pair_classifier_feature_shape_and_scalars():
    hla = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    pep = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    features = PairClassifierHead.build_pair_features(hla, pep)

    assert features.shape == (2, 10)
    np.testing.assert_allclose(features[0, -2:].numpy(), np.array([1.0, 0.0]))
    np.testing.assert_allclose(features[1, -2:].numpy(), np.array([0.0, np.sqrt(2)]))


def test_pair_classifier_feature_shape_with_flanks():
    hla = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    pep = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    left = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    right = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    features = PairClassifierHead.build_pair_features(
        hla,
        pep,
        left_flank_embeddings=left,
        right_flank_embeddings=right,
    )

    assert features.shape == (1, 16)
    np.testing.assert_allclose(
        features[0, -6:].numpy(), np.array([0.5, 0.5, 0.0, 1.0, 0.25, 0.75])
    )


def test_merge_hla_libraries_prefers_custom_rows():
    base_df = pd.DataFrame({"allele": ["A02_01", "B07_02"]})
    base_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    extra_df = pd.DataFrame({"allele": ["HLA-A*02:01", "C03_04"]})
    extra_embeddings = np.array([[9.0, 9.0], [3.0, 4.0]], dtype=np.float32)

    merged_df, merged_embeddings = _merge_hla_libraries(
        base_hla_df=base_df,
        base_hla_embeddings=base_embeddings,
        extra_hla_df=extra_df,
        extra_hla_embeddings=extra_embeddings,
    )

    assert merged_df["allele"].tolist() == ["HLA-A*02:01", "C03_04", "B07_02"]
    np.testing.assert_allclose(
        merged_embeddings,
        np.array([[9.0, 9.0], [3.0, 4.0], [0.0, 1.0]], dtype=np.float32),
    )


def test_train_binding_classifier_with_mocked_embeddings(tmp_path, monkeypatch):
    peptide_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    allele_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    train_dataset = IndexedBindingDataset(
        peptide_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        allele_indices=np.array([0, 0, 1, 1], dtype=np.int64),
        labels=np.array([1, 1, 0, 0], dtype=np.float32),
    )
    val_dataset = IndexedBindingDataset(
        peptide_indices=np.array([0, 2], dtype=np.int64),
        allele_indices=np.array([0, 1], dtype=np.int64),
        labels=np.array([1, 0], dtype=np.float32),
    )
    prepared = PreparedBindingData(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        peptide_embeddings=peptide_embeddings,
        allele_embeddings=allele_embeddings,
        peptide_encoder=None,
        train_positive_fraction=0.5,
        total_rows=6,
        supported_rows=6,
        dropped_rows=0,
        unique_peptides=4,
        unique_alleles=2,
    )

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )

    out_dir = tmp_path / "classifier"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=2,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        learning_rate=0.05,
        device="cpu",
    )

    assert (out_dir / "binding_classifier.pt").exists()
    assert (out_dir / "binding_classifier_metrics.json").exists()
    assert summary["best_epoch"] >= 1
    assert summary["best_metrics"]["val_accuracy"] >= 0.5
    assert summary["hla_file_path"] is None
    assert summary["init_peptide_encoder_from_pretrained"] is True
    assert summary["init_flank_encoder_from_pretrained"] is True

    with open(out_dir / "binding_classifier_metrics.json", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["hidden_dims"] == [8]
    assert payload["init_peptide_encoder_from_pretrained"] is True
    assert payload["init_flank_encoder_from_pretrained"] is True


def test_predict_binding_classifier_with_mocked_assets(tmp_path, monkeypatch):
    class DummyClassifier(torch.nn.Module):
        def forward(self, hla_embeddings, peptide_embeddings):
            return torch.sum(
                hla_embeddings * peptide_embeddings, dim=-1
            ) - torch.linalg.vector_norm(hla_embeddings - peptide_embeddings, dim=-1)

    hla_df = pd.DataFrame({"allele": ["A02_01", "B07_02"]})
    hla_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    peptide_embedding_map = {
        "SIINFEKL": np.array([1.0, 0.0], dtype=np.float32),
        "LLFGYPVYV": np.array([0.0, 1.0], dtype=np.float32),
    }

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._load_binding_classifier_checkpoint",
        lambda checkpoint_path,
        device,
        use_pseudo=None,
        input_validator=None: LoadedBindingClassifier(
            model=DummyClassifier(),
            device="cpu",
            use_pseudo=False,
            embedding_dim=2,
            peptide_encoder=None,
        ),
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._load_classifier_assets",
        lambda device, use_pseudo: (object(), hla_df, hla_embeddings),
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._embed_unique_peptides",
        lambda peptide_encoder,
        peptides,
        embedding_dim,
        batch_size,
        device,
        verbose=False: np.stack(
            [peptide_embedding_map[peptide] for peptide in peptides],
            axis=0,
        ).astype(np.float32),
    )

    input_csv = tmp_path / "pairs.csv"
    pd.DataFrame(
        [
            {"mhc": "HLA-A*02:01", "pep": "SIINFEKL"},
            {"mhc": "HLA-B*07:02", "pep": "LLFGYPVYV"},
            {"mhc": "HLA-C*03:04", "pep": "LLFGYPVYV"},
            {"mhc": "HLA-A*02:01", "pep": "BAD"},
        ]
    ).to_csv(input_csv, index=False)

    output_csv = tmp_path / "scored.csv"
    summary = predict_binding_classifier(
        dataset_path=input_csv,
        checkpoint_path=tmp_path / "binding_classifier.pt",
        out_file=output_csv,
        device="cpu",
        batch_size=2,
        embedding_batch_size=2,
    )

    assert output_csv.exists()
    scored_df = pd.read_csv(output_csv)
    assert summary["supported_rows"] == 2
    assert scored_df["classifier_status"].tolist() == [
        "ok",
        "ok",
        "unsupported_allele",
        "invalid_length",
    ]
    assert scored_df["classifier_probability"].notna().sum() == 2
    assert scored_df.loc[0, "classifier_probability"] > 0.5
    assert scored_df.loc[2, "classifier_supported"] == 0
    assert summary["hla_file_path"] is None


def test_train_binding_classifier_with_finetune_mode(tmp_path, monkeypatch):
    class DummyPeptideEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x

    prepared = PreparedBindingData(
        train_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        val_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        peptide_embeddings=None,
        allele_embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        peptide_encoder=DummyPeptideEncoder(),
        train_positive_fraction=0.5,
        total_rows=2,
        supported_rows=2,
        dropped_rows=0,
        unique_peptides=2,
        unique_alleles=1,
    )

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._run_classifier_epoch_with_peptide_encoder",
        lambda *args, **kwargs: (
            {
                "loss": 0.1,
                "accuracy": 0.9,
                "auroc": 0.7,
                "average_precision": 0.6,
            }
            if kwargs.get("optimizer") is not None
            else {
                "loss": 0.2,
                "accuracy": 0.8,
                "auroc": 0.7,
                "average_precision": 0.6,
            }
        ),
    )

    out_dir = tmp_path / "classifier_finetune"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=1,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        learning_rate=0.01,
        fine_tune_peptide_encoder=True,
        encoder_learning_rate=1e-5,
        device="cpu",
    )

    checkpoint = torch.load(out_dir / "binding_classifier.pt", map_location="cpu")
    assert "peptide_encoder_state_dict" in checkpoint
    assert summary["fine_tune_peptide_encoder"] is True
    assert summary["encoder_learning_rate"] == 1e-5


def test_train_binding_classifier_with_hla_finetune_mode(tmp_path, monkeypatch):
    class DummyHlaEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x.mean(dim=1) * self.weight

    prepared = PreparedBindingData(
        train_dataset=IndexedBindingDataset(
            peptide_indices=np.array([0, 1], dtype=np.int64),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        val_dataset=IndexedBindingDataset(
            peptide_indices=np.array([0, 1], dtype=np.int64),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        peptide_embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        allele_embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        peptide_encoder=None,
        train_positive_fraction=0.5,
        total_rows=2,
        supported_rows=2,
        dropped_rows=0,
        unique_peptides=2,
        unique_alleles=1,
        hla_esm_embeddings=np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32),
        hla_encoder=DummyHlaEncoder(),
    )

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._run_classifier_epoch_with_hla_encoder",
        lambda *args, **kwargs: (
            {
                "loss": 0.1,
                "accuracy": 0.9,
                "auroc": 0.8,
                "average_precision": 0.7,
            }
            if kwargs.get("optimizer") is not None
            else {
                "loss": 0.2,
                "accuracy": 0.8,
                "auroc": 0.8,
                "average_precision": 0.7,
            }
        ),
    )

    out_dir = tmp_path / "classifier_hla_finetune"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=1,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        learning_rate=0.01,
        fine_tune_hla_encoder=True,
        hla_encoder_learning_rate=5e-6,
        device="cpu",
    )

    checkpoint = torch.load(out_dir / "binding_classifier.pt", map_location="cpu")
    assert "hla_encoder_state_dict" in checkpoint
    assert summary["fine_tune_hla_encoder"] is True
    assert summary["hla_encoder_learning_rate"] == 5e-6


def test_train_binding_classifier_with_joint_finetune_mode(tmp_path, monkeypatch):
    class DummyPeptideEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x

    class DummyHlaEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x.mean(dim=1) * self.weight

    prepared = PreparedBindingData(
        train_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        val_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        peptide_embeddings=None,
        allele_embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        peptide_encoder=DummyPeptideEncoder(),
        train_positive_fraction=0.5,
        total_rows=2,
        supported_rows=2,
        dropped_rows=0,
        unique_peptides=2,
        unique_alleles=1,
        hla_esm_embeddings=np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32),
        hla_encoder=DummyHlaEncoder(),
    )

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._run_classifier_epoch_with_encoders",
        lambda *args, **kwargs: (
            {
                "loss": 0.1,
                "accuracy": 0.9,
                "auroc": 0.85,
                "average_precision": 0.75,
            }
            if kwargs.get("optimizer") is not None
            else {
                "loss": 0.2,
                "accuracy": 0.8,
                "auroc": 0.85,
                "average_precision": 0.75,
            }
        ),
    )

    out_dir = tmp_path / "classifier_joint_finetune"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=1,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        learning_rate=0.01,
        fine_tune_peptide_encoder=True,
        fine_tune_hla_encoder=True,
        encoder_learning_rate=1e-5,
        hla_encoder_learning_rate=5e-6,
        device="cpu",
    )

    checkpoint = torch.load(out_dir / "binding_classifier.pt", map_location="cpu")
    assert "peptide_encoder_state_dict" in checkpoint
    assert "hla_encoder_state_dict" in checkpoint
    assert summary["fine_tune_peptide_encoder"] is True
    assert summary["fine_tune_hla_encoder"] is True


def test_train_binding_classifier_with_separate_flank_encoder(tmp_path, monkeypatch):
    class DummyPeptideEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x

    class DummyFlankEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, x):
            return x * self.weight

    prepared = PreparedBindingData(
        train_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
            left_flank_sequences=np.array(["L", "M"]),
            right_flank_sequences=np.array(["R", "S"]),
        ),
        val_dataset=SequenceBindingDataset(
            peptide_sequences=np.array(["A", "B"]),
            allele_indices=np.array([0, 0], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
            left_flank_sequences=np.array(["L", "M"]),
            right_flank_sequences=np.array(["R", "S"]),
        ),
        peptide_embeddings=None,
        allele_embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        peptide_encoder=DummyPeptideEncoder(),
        train_positive_fraction=0.5,
        total_rows=2,
        supported_rows=2,
        dropped_rows=0,
        unique_peptides=2,
        unique_alleles=1,
        flank_encoder=DummyFlankEncoder(),
        use_flanks=True,
    )

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._run_classifier_epoch_with_peptide_encoder",
        lambda *args, **kwargs: (
            {
                "loss": 0.1,
                "accuracy": 0.9,
                "auroc": 0.82,
                "average_precision": 0.73,
            }
            if kwargs.get("optimizer") is not None
            else {
                "loss": 0.2,
                "accuracy": 0.8,
                "auroc": 0.82,
                "average_precision": 0.73,
            }
        ),
    )

    out_dir = tmp_path / "classifier_sep_flank"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=1,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        learning_rate=0.01,
        use_flanks=True,
        separate_flank_encoder=True,
        fine_tune_peptide_encoder=True,
        fine_tune_flank_encoder=True,
        encoder_learning_rate=1e-5,
        flank_encoder_learning_rate=2e-5,
        device="cpu",
    )

    checkpoint = torch.load(out_dir / "binding_classifier.pt", map_location="cpu")
    assert "peptide_encoder_state_dict" in checkpoint
    assert "flank_encoder_state_dict" in checkpoint
    assert summary["separate_flank_encoder"] is True
    assert summary["fine_tune_flank_encoder"] is True
    assert summary["flank_encoder_learning_rate"] == 2e-5


def test_train_binding_classifier_with_early_stopping(tmp_path, monkeypatch):
    peptide_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    allele_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    prepared = PreparedBindingData(
        train_dataset=IndexedBindingDataset(
            peptide_indices=np.array([0, 1, 2, 3], dtype=np.int64),
            allele_indices=np.array([0, 0, 1, 1], dtype=np.int64),
            labels=np.array([1, 1, 0, 0], dtype=np.float32),
        ),
        val_dataset=IndexedBindingDataset(
            peptide_indices=np.array([0, 2], dtype=np.int64),
            allele_indices=np.array([0, 1], dtype=np.int64),
            labels=np.array([1, 0], dtype=np.float32),
        ),
        peptide_embeddings=peptide_embeddings,
        allele_embeddings=allele_embeddings,
        peptide_encoder=None,
        train_positive_fraction=0.5,
        total_rows=6,
        supported_rows=6,
        dropped_rows=0,
        unique_peptides=4,
        unique_alleles=2,
    )

    call_state = {"count": 0}

    def fake_epoch(*args, **kwargs):
        if kwargs.get("optimizer") is not None:
            return {"loss": 0.1, "accuracy": 0.9}
        call_state["count"] += 1
        val_ap = 0.8 if call_state["count"] == 1 else 0.7
        return {
            "loss": 0.2,
            "accuracy": 0.8,
            "auroc": 0.9,
            "average_precision": val_ap,
        }

    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier.prepare_binding_classifier_data",
        lambda **kwargs: prepared,
    )
    monkeypatch.setattr(
        "fennomix_mhc.binding_classifier._run_classifier_epoch",
        fake_epoch,
    )

    out_dir = tmp_path / "classifier_early_stop"
    summary = train_binding_classifier(
        dataset_path="dummy.csv",
        out_folder=out_dir,
        epochs=5,
        batch_size=2,
        hidden_dims=(8,),
        dropout=0.0,
        head_learning_rate=0.05,
        device="cpu",
        early_stopping_patience=1,
    )

    assert summary["best_epoch"] == 1
    assert summary["epochs_completed"] == 2
    assert summary["early_stopping_patience"] == 1
