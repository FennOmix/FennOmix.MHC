"""Supervised classifier with frozen or optionally fine-tuned FennOmix-MHC encoders."""

from __future__ import annotations

import json
import logging
import math
import pickle
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from fennomix_mhc.constants._const import (
    D_MODEL,
    FENNOMIXMHC_MODEL_DIR,
    MHC_EMBEDDING_PATH,
    MHC_EMBEDDING_PSEUDO_PATH,
    MHC_MODEL_PATH,
    MHC_MODEL_PSEUDO_PATH,
    PEPTIDE_MODEL_PATH,
    PEPTIDE_MODEL_PSEUDO_PATH,
    global_settings,
)


def normalize_allele_name(allele: str) -> str:
    """Normalize HLA allele names to the FennOmix style, e.g. ``A02_01``."""

    token = str(allele).strip().upper()
    if not token:
        return ""

    token = token.replace("HLA-", "")
    token = token.replace("HLA", "")
    token = token.replace("*", "")
    token = token.replace(":", "_")

    compact_match = re.fullmatch(r"([A-Z]+)(\d{2})(\d{2})(?:_(\d{2}))?", token)
    if compact_match:
        prefix, field1, field2, field3 = compact_match.groups()
        normalized = f"{prefix}{field1}_{field2}"
        if field3 is not None:
            normalized = f"{normalized}_{field3}"
        return normalized

    underscore_match = re.fullmatch(r"([A-Z]+\d{2})_(\d{2})(?:_(\d{2}))?", token)
    if underscore_match:
        prefix, field2, field3 = underscore_match.groups()
        normalized = f"{prefix}_{field2}"
        if field3 is not None:
            normalized = f"{normalized}_{field3}"
        return normalized

    return token


def _resolve_device(device: str) -> str:
    """Resolve unsupported accelerator requests to CPU."""

    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA is not available. Falling back to CPU.")
        return "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        logging.warning("MPS is not available. Falling back to CPU.")
        return "cpu"
    return device


def load_binding_dataframe(
    csv_path: str | Path,
    peptide_column: str = "pep",
    allele_column: str = "mhc",
    label_column: str = "label",
    left_flank_column: str = "left",
    right_flank_column: str = "right",
    use_flanks: bool = False,
    min_peptide_length: int = 8,
    max_peptide_length: int = 15,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load pair-labeled peptide/HLA data for supervised classification."""

    usecols = [peptide_column, allele_column, label_column]
    if use_flanks:
        usecols.extend([left_flank_column, right_flank_column])

    df = pd.read_csv(
        csv_path,
        usecols=usecols,
        nrows=max_rows,
    )
    rename_map = {
        peptide_column: "sequence",
        allele_column: "allele",
        label_column: "label",
    }
    if use_flanks:
        rename_map[left_flank_column] = "left_flank"
        rename_map[right_flank_column] = "right_flank"
    df = df.rename(columns=rename_map)
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["allele"] = df["allele"].map(normalize_allele_name)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    if use_flanks:
        df["left_flank"] = (
            df["left_flank"].fillna("").astype(str).str.strip().str.upper()
        )
        df["right_flank"] = (
            df["right_flank"].fillna("").astype(str).str.strip().str.upper()
        )

    peptide_lengths = df["sequence"].str.len()
    valid_labels = df["label"].isin([0, 1])
    valid_lengths = peptide_lengths.between(min_peptide_length, max_peptide_length)
    valid_alleles = df["allele"].str.len() > 0

    filtered_df = df[valid_labels & valid_lengths & valid_alleles].copy()
    filtered_df["label"] = filtered_df["label"].astype(np.float32)
    filtered_df.reset_index(drop=True, inplace=True)
    return filtered_df


def stratified_train_val_split(
    labels: np.ndarray,
    validation_fraction: float = 0.05,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/validation sets while preserving label ratios."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)

        if len(idx) <= 1:
            train_parts.append(idx)
            continue

        n_val = int(round(len(idx) * validation_fraction))
        n_val = max(1, min(n_val, len(idx) - 1))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])

    train_idx = (
        np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    )
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    return train_idx, val_idx


def _load_classifier_assets(
    device: str,
    use_pseudo: bool = False,
) -> tuple[nn.Module, pd.DataFrame, np.ndarray]:
    """Load the frozen peptide encoder and builtin HLA embedding library."""

    from fennomix_mhc.mhc_binding_model import ModelSeqEncoder

    device = _resolve_device(device)
    peptide_model_path = PEPTIDE_MODEL_PSEUDO_PATH if use_pseudo else PEPTIDE_MODEL_PATH
    hla_embedding_path = MHC_EMBEDDING_PSEUDO_PATH if use_pseudo else MHC_EMBEDDING_PATH
    from .model_assets import ensure_assets

    ensure_assets(
        FENNOMIXMHC_MODEL_DIR,
        [Path(peptide_model_path).name, Path(hla_embedding_path).name],
    )

    peptide_encoder = ModelSeqEncoder()
    peptide_encoder.to(device)
    peptide_encoder.load_state_dict(
        torch.load(peptide_model_path, weights_only=True, map_location=device)
    )
    peptide_encoder.eval()
    for param in peptide_encoder.parameters():
        param.requires_grad = False

    with open(hla_embedding_path, "rb") as handle:
        hla_data = pickle.load(handle)

    hla_df = hla_data["protein_df"].copy()
    hla_embeddings = np.asarray(hla_data["embeds"], dtype=np.float32)
    return peptide_encoder, hla_df, hla_embeddings


def _load_frozen_peptide_encoder(
    device: str,
    use_pseudo: bool = False,
) -> nn.Module:
    """Load the pretrained peptide sequence encoder."""

    peptide_encoder, _, _ = _load_classifier_assets(
        device=device,
        use_pseudo=use_pseudo,
    )
    return peptide_encoder


def _build_random_sequence_encoder(device: str) -> nn.Module:
    """Create a randomly initialized peptide-style sequence encoder."""

    from fennomix_mhc.mhc_binding_model import ModelSeqEncoder

    device = _resolve_device(device)
    sequence_encoder = ModelSeqEncoder()
    sequence_encoder.to(device)
    sequence_encoder.eval()
    for param in sequence_encoder.parameters():
        param.requires_grad = False
    return sequence_encoder


def _load_frozen_hla_encoder(
    device: str,
    use_pseudo: bool = False,
) -> nn.Module:
    """Load the pretrained HLA encoder."""

    from fennomix_mhc.mhc_binding_model import ModelHlaEncoder, ModelSeqEncoder

    device = _resolve_device(device)
    if use_pseudo:
        hla_encoder = ModelSeqEncoder()
        model_path = MHC_MODEL_PSEUDO_PATH
    else:
        hla_encoder = ModelHlaEncoder()
        model_path = MHC_MODEL_PATH

    hla_encoder.to(device)
    hla_encoder.load_state_dict(
        torch.load(model_path, weights_only=True, map_location=device)
    )
    hla_encoder.eval()
    for param in hla_encoder.parameters():
        param.requires_grad = False
    return hla_encoder


def _load_external_hla_library(
    hla_file_path: str | Path,
    device: str,
    use_pseudo: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load a custom HLA library from `.pkl` or `.fasta`."""

    hla_file_path = str(hla_file_path)
    if hla_file_path.lower().endswith(".pkl"):
        with open(hla_file_path, "rb") as handle:
            hla_data = pickle.load(handle)
        return hla_data["protein_df"].copy(), np.asarray(
            hla_data["embeds"], dtype=np.float32
        )

    if hla_file_path.lower().endswith(".fasta"):
        from fennomix_mhc.pipeline_api import PretrainedModels

        pretrained_models = PretrainedModels(device=device, use_pseudo=use_pseudo)
        protein_df, hla_embeddings = pretrained_models.embed_proteins(hla_file_path)
        return protein_df.copy(), np.asarray(hla_embeddings, dtype=np.float32)

    raise ValueError(
        f"Unsupported HLA library format: {hla_file_path}. Please provide a .pkl or .fasta file."
    )


def _merge_hla_libraries(
    base_hla_df: pd.DataFrame,
    base_hla_embeddings: np.ndarray,
    extra_hla_df: pd.DataFrame | None = None,
    extra_hla_embeddings: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Merge builtin and custom HLA libraries, preferring custom duplicates."""

    if extra_hla_df is None or extra_hla_embeddings is None:
        return base_hla_df.copy(), np.asarray(base_hla_embeddings, dtype=np.float32)

    merged_df = pd.concat([extra_hla_df.copy(), base_hla_df.copy()], ignore_index=True)
    merged_embeddings = np.concatenate(
        [
            np.asarray(extra_hla_embeddings, dtype=np.float32),
            np.asarray(base_hla_embeddings, dtype=np.float32),
        ],
        axis=0,
    )
    normalized = merged_df["allele"].astype(str).map(normalize_allele_name)
    keep_mask = ~normalized.duplicated(keep="first")
    kept_indices = np.flatnonzero(keep_mask.to_numpy())
    merged_df = merged_df.iloc[kept_indices].reset_index(drop=True)
    merged_embeddings = merged_embeddings[kept_indices]
    return merged_df, merged_embeddings


def _load_hla_library(
    device: str,
    use_pseudo: bool,
    hla_file_path: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the builtin HLA library and optionally merge a custom one."""

    _, base_hla_df, base_hla_embeddings = _load_classifier_assets(
        device=device,
        use_pseudo=use_pseudo,
    )
    if hla_file_path is None:
        return base_hla_df, base_hla_embeddings

    extra_hla_df, extra_hla_embeddings = _load_external_hla_library(
        hla_file_path=hla_file_path,
        device=device,
        use_pseudo=use_pseudo,
    )
    return _merge_hla_libraries(
        base_hla_df=base_hla_df,
        base_hla_embeddings=base_hla_embeddings,
        extra_hla_df=extra_hla_df,
        extra_hla_embeddings=extra_hla_embeddings,
    )


def _build_allele_embedding_lookup(
    hla_df: pd.DataFrame,
    hla_embeddings: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build a normalized allele -> embedding lookup."""

    lookup: dict[str, np.ndarray] = {}
    for allele, embedding in zip(
        hla_df["allele"].astype(str), hla_embeddings, strict=False
    ):
        normalized = normalize_allele_name(allele)
        lookup.setdefault(normalized, embedding.astype(np.float32, copy=False))
    return lookup


def _build_allele_sequence_lookup(hla_df: pd.DataFrame) -> dict[str, str]:
    """Build a normalized allele -> protein sequence lookup."""

    if "sequence" not in hla_df.columns:
        raise ValueError(
            "The HLA library does not contain protein sequences required for HLA encoder fine-tuning."
        )

    lookup: dict[str, str] = {}
    for allele, sequence in zip(
        hla_df["allele"].astype(str),
        hla_df["sequence"].astype(str),
        strict=False,
    ):
        normalized = normalize_allele_name(allele)
        if normalized and sequence:
            lookup.setdefault(normalized, sequence)
    return lookup


def _pad_hla_esm_features(hla_esm_features: list[np.ndarray]) -> np.ndarray:
    """Pad variable-length HLA ESM features to a dense array."""

    if len(hla_esm_features) == 0:
        raise ValueError("hla_esm_features must not be empty.")

    max_len = max(feature.shape[0] for feature in hla_esm_features)
    embed_dim = hla_esm_features[0].shape[1]
    padded = np.zeros((len(hla_esm_features), max_len, embed_dim), dtype=np.float32)
    for i, feature in enumerate(hla_esm_features):
        padded[i, : feature.shape[0], :] = feature
    return padded


def _compute_hla_esm_features(
    allele_sequences: dict[str, str],
    device: str,
    batch_size: int = 100,
) -> dict[str, np.ndarray]:
    """Compute frozen ESM residue-level features for HLA sequences."""

    from fennomix_mhc.pipeline_api import PretrainedModels

    device = _resolve_device(device)
    pretrained_models = PretrainedModels(device=device, use_pseudo=False)
    batch_converter = pretrained_models.batch_converter
    esm_model = pretrained_models.esm2_model

    allele_items = list(allele_sequences.items())
    esm_features: dict[str, np.ndarray] = {}

    with torch.no_grad():
        for start in range(0, len(allele_items), batch_size):
            batch_items = allele_items[start : start + batch_size]
            data = [("_", sequence) for _, sequence in batch_items]
            _labels, _batch_strs, batch_tokens = batch_converter(data)
            results = esm_model(
                batch_tokens.to(device),
                repr_layers=[12],
                return_contacts=False,
            )
            batch_features = (
                results["representations"][12].detach().cpu().numpy()[:, 1:-1, :]
            )
            for (allele, _sequence), feature in zip(
                batch_items,
                batch_features,
                strict=False,
            ):
                esm_features[allele] = feature.astype(np.float32, copy=True)

    return esm_features


@dataclass
class PreparedBindingData:
    """Prepared training artefacts for the frozen-embedding classifier."""

    train_dataset: Dataset
    val_dataset: Dataset
    peptide_embeddings: np.ndarray | None
    allele_embeddings: np.ndarray
    peptide_encoder: nn.Module | None
    train_positive_fraction: float
    total_rows: int
    supported_rows: int
    dropped_rows: int
    unique_peptides: int
    unique_alleles: int
    flank_encoder: nn.Module | None = None
    left_flank_embeddings: np.ndarray | None = None
    right_flank_embeddings: np.ndarray | None = None
    use_flanks: bool = False
    hla_esm_embeddings: np.ndarray | None = None
    hla_encoder: nn.Module | None = None


@dataclass
class LoadedBindingClassifier:
    """Loaded classifier and encoder configuration for evaluation-only scoring."""

    model: PairClassifierHead
    device: str
    use_pseudo: bool
    embedding_dim: int
    peptide_encoder: nn.Module | None
    flank_encoder: nn.Module | None = None
    use_flanks: bool = False
    left_flank_column: str = "left"
    right_flank_column: str = "right"
    hla_encoder: nn.Module | None = None
    separate_flank_encoder: bool = False


class IndexedBindingDataset(Dataset):
    """Store row-wise indices into peptide/HLA embedding tables."""

    def __init__(
        self,
        peptide_indices: np.ndarray,
        allele_indices: np.ndarray,
        labels: np.ndarray,
        left_flank_indices: np.ndarray | None = None,
        right_flank_indices: np.ndarray | None = None,
    ) -> None:
        self.peptide_indices = torch.as_tensor(peptide_indices, dtype=torch.long)
        self.allele_indices = torch.as_tensor(allele_indices, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.left_flank_indices = (
            None
            if left_flank_indices is None
            else torch.as_tensor(left_flank_indices, dtype=torch.long)
        )
        self.right_flank_indices = (
            None
            if right_flank_indices is None
            else torch.as_tensor(right_flank_indices, dtype=torch.long)
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.left_flank_indices is None or self.right_flank_indices is None:
            return (
                self.peptide_indices[index],
                self.allele_indices[index],
                self.labels[index],
            )
        return (
            self.peptide_indices[index],
            self.allele_indices[index],
            self.labels[index],
            self.left_flank_indices[index],
            self.right_flank_indices[index],
        )


class SequenceBindingDataset(Dataset):
    """Store peptide sequences plus allele indices for online encoder fine-tuning."""

    def __init__(
        self,
        peptide_sequences: np.ndarray,
        allele_indices: np.ndarray,
        labels: np.ndarray,
        left_flank_sequences: np.ndarray | None = None,
        right_flank_sequences: np.ndarray | None = None,
    ) -> None:
        self.peptide_sequences = peptide_sequences.astype("U")
        self.allele_indices = torch.as_tensor(allele_indices, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.left_flank_sequences = (
            None if left_flank_sequences is None else left_flank_sequences.astype("U")
        )
        self.right_flank_sequences = (
            None if right_flank_sequences is None else right_flank_sequences.astype("U")
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        if self.left_flank_sequences is None or self.right_flank_sequences is None:
            return (
                self.peptide_sequences[index],
                self.allele_indices[index],
                self.labels[index],
            )
        return (
            self.peptide_sequences[index],
            self.allele_indices[index],
            self.labels[index],
            self.left_flank_sequences[index],
            self.right_flank_sequences[index],
        )


class PairClassifierHead(nn.Module):
    """MLP head over peptide/HLA embeddings, with optional flank features."""

    def __init__(
        self,
        embedding_dim: int = D_MODEL,
        hidden_dims: tuple[int, ...] = (512, 128),
        dropout: float = 0.2,
        use_flanks: bool = False,
    ) -> None:
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one layer size.")

        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.use_flanks = use_flanks
        self.input_dim = embedding_dim * 4 + 2
        if use_flanks:
            self.input_dim += embedding_dim * 3

        layers: list[nn.Module] = []
        in_dim = self.input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    @staticmethod
    def build_pair_features(
        hla_embeddings: torch.Tensor,
        peptide_embeddings: torch.Tensor,
        left_flank_embeddings: torch.Tensor | None = None,
        right_flank_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Construct pairwise features from the supplied embeddings."""

        abs_diff = torch.abs(hla_embeddings - peptide_embeddings)
        elementwise_product = hla_embeddings * peptide_embeddings
        cosine = F.cosine_similarity(
            hla_embeddings, peptide_embeddings, dim=-1
        ).unsqueeze(-1)
        l2_distance = torch.linalg.vector_norm(
            hla_embeddings - peptide_embeddings, dim=-1
        ).unsqueeze(-1)
        features = [
            hla_embeddings,
            peptide_embeddings,
            abs_diff,
            elementwise_product,
            cosine,
            l2_distance,
        ]
        if left_flank_embeddings is not None and right_flank_embeddings is not None:
            flank_mean = (left_flank_embeddings + right_flank_embeddings) / 2.0
            features.extend([left_flank_embeddings, right_flank_embeddings, flank_mean])
        return torch.cat(features, dim=-1)

    def forward(
        self,
        hla_embeddings: torch.Tensor,
        peptide_embeddings: torch.Tensor,
        left_flank_embeddings: torch.Tensor | None = None,
        right_flank_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.build_pair_features(
            hla_embeddings,
            peptide_embeddings,
            left_flank_embeddings=left_flank_embeddings,
            right_flank_embeddings=right_flank_embeddings,
        )
        return self.network(features).squeeze(-1)


def _call_classifier(
    model: nn.Module,
    hla_embeddings: torch.Tensor,
    peptide_embeddings: torch.Tensor,
    left_flank_embeddings: torch.Tensor | None = None,
    right_flank_embeddings: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call the classifier while staying compatible with non-flank test doubles."""

    if left_flank_embeddings is not None and right_flank_embeddings is not None:
        return model(
            hla_embeddings,
            peptide_embeddings,
            left_flank_embeddings=left_flank_embeddings,
            right_flank_embeddings=right_flank_embeddings,
        )
    return model(hla_embeddings, peptide_embeddings)


def prepare_binding_classifier_data(
    dataset_path: str | Path,
    validation_dataset_path: str | Path | None = None,
    embedding_batch_size: int = 4096,
    device: str = "cuda",
    use_pseudo: bool = False,
    hla_file_path: str | Path | None = None,
    use_flanks: bool = False,
    left_flank_column: str = "left",
    right_flank_column: str = "right",
    separate_flank_encoder: bool = False,
    fine_tune_peptide_encoder: bool = False,
    fine_tune_hla_encoder: bool = False,
    init_peptide_encoder_from_pretrained: bool = True,
    init_flank_encoder_from_pretrained: bool = True,
    validation_fraction: float = 0.05,
    random_state: int = 42,
    min_peptide_length: int = 8,
    max_peptide_length: int = 15,
    max_rows: int | None = None,
) -> PreparedBindingData:
    """Prepare indexed datasets and frozen embedding tables for training."""

    if fine_tune_hla_encoder and use_pseudo:
        raise ValueError(
            "fine_tune_hla_encoder is currently only supported for non-pseudo models."
        )

    raw_df = load_binding_dataframe(
        dataset_path,
        left_flank_column=left_flank_column,
        right_flank_column=right_flank_column,
        use_flanks=use_flanks,
        min_peptide_length=min_peptide_length,
        max_peptide_length=max_peptide_length,
        max_rows=max_rows,
    )
    total_rows = len(raw_df)
    if total_rows == 0:
        raise ValueError("No valid rows were found in the classification dataset.")
    raw_val_df = None
    if validation_dataset_path is not None:
        raw_val_df = load_binding_dataframe(
            validation_dataset_path,
            left_flank_column=left_flank_column,
            right_flank_column=right_flank_column,
            use_flanks=use_flanks,
            min_peptide_length=min_peptide_length,
            max_peptide_length=max_peptide_length,
            max_rows=None,
        )
        if len(raw_val_df) == 0:
            raise ValueError(
                "No valid rows were found in the external validation dataset."
            )
        total_rows += len(raw_val_df)

    if init_peptide_encoder_from_pretrained:
        peptide_encoder, _, _ = _load_classifier_assets(
            device=device,
            use_pseudo=use_pseudo,
        )
    else:
        peptide_encoder = _build_random_sequence_encoder(device=device)
    flank_encoder = None
    if use_flanks and separate_flank_encoder:
        if init_flank_encoder_from_pretrained:
            flank_encoder = _load_frozen_peptide_encoder(
                device=device,
                use_pseudo=use_pseudo,
            )
        else:
            flank_encoder = _build_random_sequence_encoder(device=device)
    hla_df, hla_embeddings = _load_hla_library(
        device=device,
        use_pseudo=use_pseudo,
        hla_file_path=hla_file_path,
    )
    allele_lookup = _build_allele_embedding_lookup(hla_df, hla_embeddings)

    supported_mask = raw_df["allele"].isin(allele_lookup)
    binding_df = raw_df[supported_mask].reset_index(drop=True)
    if len(binding_df) == 0:
        raise ValueError("No dataset rows matched the builtin HLA embedding library.")
    if raw_val_df is not None:
        supported_val_mask = raw_val_df["allele"].isin(allele_lookup)
        val_binding_df = raw_val_df[supported_val_mask].reset_index(drop=True)
        if len(val_binding_df) == 0:
            raise ValueError(
                "No validation rows matched the builtin HLA embedding library."
            )
    else:
        val_binding_df = None
    supported_rows = len(binding_df) + (
        0 if val_binding_df is None else len(val_binding_df)
    )
    dropped_rows = total_rows - supported_rows

    train_binding_df = binding_df
    if val_binding_df is None:
        split_df = binding_df
    else:
        split_df = pd.concat([train_binding_df, val_binding_df], ignore_index=True)

    unique_alleles = pd.Index(split_df["allele"].unique())
    allele_to_idx = {allele: idx for idx, allele in enumerate(unique_alleles)}
    selected_hla_embeddings = np.stack(
        [allele_lookup[allele] for allele in unique_alleles],
        axis=0,
    ).astype(np.float32)

    unique_peptides = pd.Index(split_df["sequence"].unique())
    unique_left_flanks = (
        pd.Index(split_df["left_flank"].unique()) if use_flanks else pd.Index([])
    )
    unique_right_flanks = (
        pd.Index(split_df["right_flank"].unique()) if use_flanks else pd.Index([])
    )
    if val_binding_df is None:
        allele_indices = binding_df["allele"].map(allele_to_idx).to_numpy(np.int64)  # noqa: F841 - preserve archived preparation
        labels = binding_df["label"].to_numpy(np.float32)
        train_idx, val_idx = stratified_train_val_split(
            labels,
            validation_fraction=validation_fraction,
            random_state=random_state,
        )
        train_binding_df = binding_df.iloc[train_idx].reset_index(drop=True)
        val_binding_df = binding_df.iloc[val_idx].reset_index(drop=True)
    train_allele_indices = (
        train_binding_df["allele"].map(allele_to_idx).to_numpy(np.int64)
    )
    val_allele_indices = val_binding_df["allele"].map(allele_to_idx).to_numpy(np.int64)
    train_labels = train_binding_df["label"].to_numpy(np.float32)
    val_labels = val_binding_df["label"].to_numpy(np.float32)

    hla_esm_embeddings = None
    hla_encoder = None
    left_flank_embeddings = None
    right_flank_embeddings = None

    if fine_tune_peptide_encoder:
        train_dataset = SequenceBindingDataset(
            train_binding_df["sequence"].to_numpy(dtype="U"),
            train_allele_indices,
            train_labels,
            None
            if not use_flanks
            else train_binding_df["left_flank"].to_numpy(dtype="U"),
            None
            if not use_flanks
            else train_binding_df["right_flank"].to_numpy(dtype="U"),
        )
        val_dataset = SequenceBindingDataset(
            val_binding_df["sequence"].to_numpy(dtype="U"),
            val_allele_indices,
            val_labels,
            None
            if not use_flanks
            else val_binding_df["left_flank"].to_numpy(dtype="U"),
            None
            if not use_flanks
            else val_binding_df["right_flank"].to_numpy(dtype="U"),
        )
        peptide_embeddings = None
        if fine_tune_hla_encoder:
            hla_sequence_lookup = _build_allele_sequence_lookup(hla_df)
            missing_sequences = [
                allele for allele in unique_alleles if allele not in hla_sequence_lookup
            ]
            if missing_sequences:
                raise ValueError(
                    "Missing HLA protein sequences for fine-tuning: "
                    + ", ".join(missing_sequences[:10])
                )
            logging.info(
                "Embedding %d unique HLA sequences with frozen ESM2 for HLA encoder fine-tuning ...",
                len(unique_alleles),
            )
            hla_esm_lookup = _compute_hla_esm_features(
                {allele: hla_sequence_lookup[allele] for allele in unique_alleles},
                device=device,
            )
            hla_esm_embeddings = _pad_hla_esm_features(
                [hla_esm_lookup[allele] for allele in unique_alleles]
            )
            hla_encoder = _load_frozen_hla_encoder(device=device, use_pseudo=use_pseudo)
    else:
        peptide_to_idx = {peptide: idx for idx, peptide in enumerate(unique_peptides)}
        logging.info(
            "Embedding %d unique peptides for classifier training ...",
            len(unique_peptides),
        )
        peptide_embeddings = _embed_unique_peptides(
            peptide_encoder=peptide_encoder,
            peptides=unique_peptides.tolist(),
            embedding_dim=D_MODEL,
            batch_size=embedding_batch_size,
            device=device,
            verbose=True,
        )
        left_flank_to_idx: dict[str, int] = {}
        right_flank_to_idx: dict[str, int] = {}
        if use_flanks:
            left_flank_to_idx = {
                flank: idx for idx, flank in enumerate(unique_left_flanks)
            }
            right_flank_to_idx = {
                flank: idx for idx, flank in enumerate(unique_right_flanks)
            }
            logging.info(
                "Embedding %d unique left flanks and %d unique right flanks for classifier training ...",
                len(unique_left_flanks),
                len(unique_right_flanks),
            )
            flank_embedding_encoder = flank_encoder or peptide_encoder
            left_flank_embeddings = _embed_unique_peptides(
                peptide_encoder=flank_embedding_encoder,
                peptides=unique_left_flanks.tolist(),
                embedding_dim=D_MODEL,
                batch_size=embedding_batch_size,
                device=device,
                verbose=True,
            )
            right_flank_embeddings = _embed_unique_peptides(
                peptide_encoder=flank_embedding_encoder,
                peptides=unique_right_flanks.tolist(),
                embedding_dim=D_MODEL,
                batch_size=embedding_batch_size,
                device=device,
                verbose=True,
            )
        train_peptide_indices = (
            train_binding_df["sequence"].map(peptide_to_idx).to_numpy(np.int64)
        )
        val_peptide_indices = (
            val_binding_df["sequence"].map(peptide_to_idx).to_numpy(np.int64)
        )
        train_left_flank_indices = (
            None
            if not use_flanks
            else train_binding_df["left_flank"]
            .map(left_flank_to_idx)
            .to_numpy(np.int64)
        )
        val_left_flank_indices = (
            None
            if not use_flanks
            else val_binding_df["left_flank"].map(left_flank_to_idx).to_numpy(np.int64)
        )
        train_right_flank_indices = (
            None
            if not use_flanks
            else train_binding_df["right_flank"]
            .map(right_flank_to_idx)
            .to_numpy(np.int64)
        )
        val_right_flank_indices = (
            None
            if not use_flanks
            else val_binding_df["right_flank"]
            .map(right_flank_to_idx)
            .to_numpy(np.int64)
        )
        train_dataset = IndexedBindingDataset(
            train_peptide_indices,
            train_allele_indices,
            train_labels,
            train_left_flank_indices,
            train_right_flank_indices,
        )
        val_dataset = IndexedBindingDataset(
            val_peptide_indices,
            val_allele_indices,
            val_labels,
            val_left_flank_indices,
            val_right_flank_indices,
        )

        if fine_tune_hla_encoder:
            hla_sequence_lookup = _build_allele_sequence_lookup(hla_df)
            missing_sequences = [
                allele for allele in unique_alleles if allele not in hla_sequence_lookup
            ]
            if missing_sequences:
                raise ValueError(
                    "Missing HLA protein sequences for fine-tuning: "
                    + ", ".join(missing_sequences[:10])
                )
            logging.info(
                "Embedding %d unique HLA sequences with frozen ESM2 for HLA encoder fine-tuning ...",
                len(unique_alleles),
            )
            hla_esm_lookup = _compute_hla_esm_features(
                {allele: hla_sequence_lookup[allele] for allele in unique_alleles},
                device=device,
            )
            hla_esm_embeddings = _pad_hla_esm_features(
                [hla_esm_lookup[allele] for allele in unique_alleles]
            )
            hla_encoder = _load_frozen_hla_encoder(device=device, use_pseudo=use_pseudo)

    return PreparedBindingData(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        peptide_embeddings=peptide_embeddings,
        allele_embeddings=selected_hla_embeddings,
        left_flank_embeddings=left_flank_embeddings,
        right_flank_embeddings=right_flank_embeddings,
        peptide_encoder=peptide_encoder,
        flank_encoder=flank_encoder,
        train_positive_fraction=float(train_labels.mean()),
        total_rows=total_rows,
        supported_rows=supported_rows,
        dropped_rows=dropped_rows,
        unique_peptides=len(unique_peptides),
        unique_alleles=len(unique_alleles),
        use_flanks=use_flanks,
        hla_esm_embeddings=hla_esm_embeddings,
        hla_encoder=hla_encoder,
    )


def _embed_unique_peptides(
    peptide_encoder: nn.Module,
    peptides: list[str],
    embedding_dim: int,
    batch_size: int,
    device: str,
    verbose: bool = False,
) -> np.ndarray:
    """Embed unique peptides with the frozen peptide encoder."""

    from fennomix_mhc.mhc_binding_model import embed_peptides

    return embed_peptides(
        peptide_encoder,
        peptides,
        d_model=embedding_dim,
        batch_size=batch_size,
        device=_resolve_device(device),
        verbose=verbose,
    ).astype(np.float32)


def _roc_auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos_count = int(labels.sum())
    neg_count = int(len(labels) - pos_count)
    if pos_count == 0 or neg_count == 0:
        return float("nan")

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sum_pos_ranks = ranks[labels == 1].sum()
    return float(
        (sum_pos_ranks - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)
    )


def _average_precision_score(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos_count = int(labels.sum())
    if pos_count == 0:
        return float("nan")

    order = np.argsort(scores)[::-1]
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels)
    precision = true_positives / np.arange(1, len(sorted_labels) + 1)
    recall = true_positives / pos_count
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    total_steps: int,
    warmup_fraction: float,
) -> LambdaLR | None:
    """Build an optional batch-level learning-rate scheduler."""

    scheduler_name = scheduler_name.lower()
    if scheduler_name in {"none", "off", ""}:
        return None
    if scheduler_name != "cosine":
        raise ValueError(
            f"Unsupported scheduler `{scheduler_name}`. Use `none` or `cosine`."
        )
    if total_steps <= 0:
        return None

    warmup_steps = int(round(total_steps * warmup_fraction))
    warmup_steps = max(0, min(warmup_steps, max(total_steps - 1, 0)))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))

        if total_steps <= warmup_steps + 1:
            return 1.0

        progress = (current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _run_classifier_epoch(
    model: PairClassifierHead,
    loader: DataLoader,
    peptide_embeddings: np.ndarray,
    allele_embeddings: np.ndarray,
    left_flank_embeddings: np.ndarray | None,
    right_flank_embeddings: np.ndarray | None,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    collect_ranking_metrics: bool = False,
) -> dict[str, float]:
    """Run one train or validation epoch."""

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            peptide_idx, allele_idx, labels = batch
            left_idx = right_idx = None
        else:
            peptide_idx, allele_idx, labels, left_idx, right_idx = batch
        peptide_batch = torch.from_numpy(peptide_embeddings[peptide_idx.numpy()]).to(
            device
        )
        allele_batch = torch.from_numpy(allele_embeddings[allele_idx.numpy()]).to(
            device
        )
        left_flank_batch = None
        right_flank_batch = None
        if left_idx is not None and right_idx is not None:
            left_flank_batch = torch.from_numpy(
                left_flank_embeddings[left_idx.numpy()]
            ).to(device)
            right_flank_batch = torch.from_numpy(
                right_flank_embeddings[right_idx.numpy()]
            ).to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = _call_classifier(
                model,
                allele_batch,
                peptide_batch,
                left_flank_embeddings=left_flank_batch,
                right_flank_embeddings=right_flank_batch,
            )
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        batch_size = labels.shape[0]
        total_examples += batch_size
        total_loss += float(loss.item()) * batch_size

        batch_logits = logits.detach().cpu().numpy()
        batch_labels = labels.detach().cpu().numpy()
        total_correct += int(((batch_logits >= 0) == batch_labels.astype(bool)).sum())

        if collect_ranking_metrics:
            logits_list.append(batch_logits)
            labels_list.append(batch_labels)

    metrics = {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }

    if collect_ranking_metrics and logits_list:
        epoch_logits = np.concatenate(logits_list)
        epoch_labels = np.concatenate(labels_list)
        epoch_probs = 1.0 / (1.0 + np.exp(-epoch_logits))
        metrics["auroc"] = _roc_auc_score(epoch_labels, epoch_probs)
        metrics["average_precision"] = _average_precision_score(
            epoch_labels, epoch_probs
        )

    return metrics


def _run_classifier_epoch_with_peptide_encoder(
    model: PairClassifierHead,
    peptide_encoder: nn.Module,
    flank_encoder: nn.Module | None,
    loader: DataLoader,
    allele_embeddings: np.ndarray,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    collect_ranking_metrics: bool = False,
) -> dict[str, float]:
    """Run one train or validation epoch while fine-tuning the peptide encoder."""

    from fennomix_mhc.mhc_binding_model import get_ascii_indices

    training = optimizer is not None
    model.train(training)
    peptide_encoder.train(training)
    if flank_encoder is not None:
        flank_encoder.train(
            training
            and any(param.requires_grad for param in flank_encoder.parameters())
        )

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            peptide_sequences, allele_idx, labels = batch
            left_flank_sequences = right_flank_sequences = None
        else:
            (
                peptide_sequences,
                allele_idx,
                labels,
                left_flank_sequences,
                right_flank_sequences,
            ) = batch
        peptide_tokens = get_ascii_indices(list(peptide_sequences)).to(device)
        allele_batch = torch.from_numpy(allele_embeddings[allele_idx.numpy()]).to(
            device
        )
        left_flank_batch = None
        right_flank_batch = None
        if left_flank_sequences is not None and right_flank_sequences is not None:
            left_flank_tokens = get_ascii_indices(list(left_flank_sequences)).to(device)
            right_flank_tokens = get_ascii_indices(list(right_flank_sequences)).to(
                device
            )
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            peptide_batch = peptide_encoder(peptide_tokens)
            if left_flank_sequences is not None and right_flank_sequences is not None:
                flank_model = flank_encoder or peptide_encoder
                left_flank_batch = flank_model(left_flank_tokens)
                right_flank_batch = flank_model(right_flank_tokens)
            logits = _call_classifier(
                model,
                allele_batch,
                peptide_batch,
                left_flank_embeddings=left_flank_batch,
                right_flank_embeddings=right_flank_batch,
            )
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        batch_size = labels.shape[0]
        total_examples += batch_size
        total_loss += float(loss.item()) * batch_size

        batch_logits = logits.detach().cpu().numpy()
        batch_labels = labels.detach().cpu().numpy()
        total_correct += int(((batch_logits >= 0) == batch_labels.astype(bool)).sum())

        if collect_ranking_metrics:
            logits_list.append(batch_logits)
            labels_list.append(batch_labels)

    metrics = {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }

    if collect_ranking_metrics and logits_list:
        epoch_logits = np.concatenate(logits_list)
        epoch_labels = np.concatenate(labels_list)
        epoch_probs = 1.0 / (1.0 + np.exp(-epoch_logits))
        metrics["auroc"] = _roc_auc_score(epoch_labels, epoch_probs)
        metrics["average_precision"] = _average_precision_score(
            epoch_labels, epoch_probs
        )

    return metrics


def _run_classifier_epoch_with_hla_encoder(
    model: PairClassifierHead,
    hla_encoder: nn.Module,
    loader: DataLoader,
    peptide_embeddings: np.ndarray,
    hla_esm_embeddings: np.ndarray,
    left_flank_embeddings: np.ndarray | None,
    right_flank_embeddings: np.ndarray | None,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    collect_ranking_metrics: bool = False,
) -> dict[str, float]:
    """Run one train or validation epoch while fine-tuning the HLA encoder."""

    training = optimizer is not None
    model.train(training)
    hla_encoder.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            peptide_idx, allele_idx, labels = batch
            left_idx = right_idx = None
        else:
            peptide_idx, allele_idx, labels, left_idx, right_idx = batch
        peptide_batch = torch.from_numpy(peptide_embeddings[peptide_idx.numpy()]).to(
            device
        )
        hla_batch = torch.from_numpy(hla_esm_embeddings[allele_idx.numpy()]).to(device)
        left_flank_batch = None
        right_flank_batch = None
        if left_idx is not None and right_idx is not None:
            left_flank_batch = torch.from_numpy(
                left_flank_embeddings[left_idx.numpy()]
            ).to(device)
            right_flank_batch = torch.from_numpy(
                right_flank_embeddings[right_idx.numpy()]
            ).to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            allele_batch = hla_encoder(hla_batch)
            logits = _call_classifier(
                model,
                allele_batch,
                peptide_batch,
                left_flank_embeddings=left_flank_batch,
                right_flank_embeddings=right_flank_batch,
            )
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        batch_size = labels.shape[0]
        total_examples += batch_size
        total_loss += float(loss.item()) * batch_size

        batch_logits = logits.detach().cpu().numpy()
        batch_labels = labels.detach().cpu().numpy()
        total_correct += int(((batch_logits >= 0) == batch_labels.astype(bool)).sum())

        if collect_ranking_metrics:
            logits_list.append(batch_logits)
            labels_list.append(batch_labels)

    metrics = {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }

    if collect_ranking_metrics and logits_list:
        epoch_logits = np.concatenate(logits_list)
        epoch_labels = np.concatenate(labels_list)
        epoch_probs = 1.0 / (1.0 + np.exp(-epoch_logits))
        metrics["auroc"] = _roc_auc_score(epoch_labels, epoch_probs)
        metrics["average_precision"] = _average_precision_score(
            epoch_labels, epoch_probs
        )

    return metrics


def _run_classifier_epoch_with_encoders(
    model: PairClassifierHead,
    peptide_encoder: nn.Module,
    flank_encoder: nn.Module | None,
    hla_encoder: nn.Module,
    loader: DataLoader,
    hla_esm_embeddings: np.ndarray,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    collect_ranking_metrics: bool = False,
) -> dict[str, float]:
    """Run one train or validation epoch while fine-tuning both encoders."""

    from fennomix_mhc.mhc_binding_model import get_ascii_indices

    training = optimizer is not None
    model.train(training)
    peptide_encoder.train(training)
    if flank_encoder is not None:
        flank_encoder.train(
            training
            and any(param.requires_grad for param in flank_encoder.parameters())
        )
    hla_encoder.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            peptide_sequences, allele_idx, labels = batch
            left_flank_sequences = right_flank_sequences = None
        else:
            (
                peptide_sequences,
                allele_idx,
                labels,
                left_flank_sequences,
                right_flank_sequences,
            ) = batch
        peptide_tokens = get_ascii_indices(list(peptide_sequences)).to(device)
        hla_batch = torch.from_numpy(hla_esm_embeddings[allele_idx.numpy()]).to(device)
        left_flank_batch = None
        right_flank_batch = None
        if left_flank_sequences is not None and right_flank_sequences is not None:
            left_flank_tokens = get_ascii_indices(list(left_flank_sequences)).to(device)
            right_flank_tokens = get_ascii_indices(list(right_flank_sequences)).to(
                device
            )
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            peptide_batch = peptide_encoder(peptide_tokens)
            allele_batch = hla_encoder(hla_batch)
            if left_flank_sequences is not None and right_flank_sequences is not None:
                flank_model = flank_encoder or peptide_encoder
                left_flank_batch = flank_model(left_flank_tokens)
                right_flank_batch = flank_model(right_flank_tokens)
            logits = _call_classifier(
                model,
                allele_batch,
                peptide_batch,
                left_flank_embeddings=left_flank_batch,
                right_flank_embeddings=right_flank_batch,
            )
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        batch_size = labels.shape[0]
        total_examples += batch_size
        total_loss += float(loss.item()) * batch_size

        batch_logits = logits.detach().cpu().numpy()
        batch_labels = labels.detach().cpu().numpy()
        total_correct += int(((batch_logits >= 0) == batch_labels.astype(bool)).sum())

        if collect_ranking_metrics:
            logits_list.append(batch_logits)
            labels_list.append(batch_labels)

    metrics = {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }

    if collect_ranking_metrics and logits_list:
        epoch_logits = np.concatenate(logits_list)
        epoch_labels = np.concatenate(labels_list)
        epoch_probs = 1.0 / (1.0 + np.exp(-epoch_logits))
        metrics["auroc"] = _roc_auc_score(epoch_labels, epoch_probs)
        metrics["average_precision"] = _average_precision_score(
            epoch_labels, epoch_probs
        )

    return metrics


def _predict_classifier_logits(
    model: PairClassifierHead,
    peptide_indices: np.ndarray,
    allele_indices: np.ndarray,
    peptide_embeddings: np.ndarray,
    allele_embeddings: np.ndarray,
    left_flank_indices: np.ndarray | None,
    right_flank_indices: np.ndarray | None,
    left_flank_embeddings: np.ndarray | None,
    right_flank_embeddings: np.ndarray | None,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Predict logits for peptide/HLA pairs indexed into embedding tables."""

    model.eval()
    logits = np.empty(len(peptide_indices), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(peptide_indices), batch_size):
            stop = min(start + batch_size, len(peptide_indices))
            peptide_batch = torch.from_numpy(
                peptide_embeddings[peptide_indices[start:stop]]
            )
            peptide_batch = peptide_batch.to(device)
            allele_batch = torch.from_numpy(
                allele_embeddings[allele_indices[start:stop]]
            )
            allele_batch = allele_batch.to(device)
            left_flank_batch = None
            right_flank_batch = None
            if (
                left_flank_indices is not None
                and right_flank_indices is not None
                and left_flank_embeddings is not None
                and right_flank_embeddings is not None
            ):
                left_flank_batch = torch.from_numpy(
                    left_flank_embeddings[left_flank_indices[start:stop]]
                ).to(device)
                right_flank_batch = torch.from_numpy(
                    right_flank_embeddings[right_flank_indices[start:stop]]
                ).to(device)
            logits[start:stop] = (
                _call_classifier(
                    model,
                    allele_batch,
                    peptide_batch,
                    left_flank_embeddings=left_flank_batch,
                    right_flank_embeddings=right_flank_batch,
                )
                .cpu()
                .numpy()
            )

    return logits


def _predict_classifier_logits_with_hla_encoder(
    model: PairClassifierHead,
    hla_encoder: nn.Module,
    peptide_indices: np.ndarray,
    allele_indices: np.ndarray,
    peptide_embeddings: np.ndarray,
    hla_esm_embeddings: np.ndarray,
    left_flank_indices: np.ndarray | None,
    right_flank_indices: np.ndarray | None,
    left_flank_embeddings: np.ndarray | None,
    right_flank_embeddings: np.ndarray | None,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Predict logits with a fine-tuned HLA encoder."""

    model.eval()
    hla_encoder.eval()
    logits = np.empty(len(peptide_indices), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(peptide_indices), batch_size):
            stop = min(start + batch_size, len(peptide_indices))
            peptide_batch = torch.from_numpy(
                peptide_embeddings[peptide_indices[start:stop]]
            )
            peptide_batch = peptide_batch.to(device)
            hla_batch = torch.from_numpy(hla_esm_embeddings[allele_indices[start:stop]])
            hla_batch = hla_batch.to(device)
            allele_batch = hla_encoder(hla_batch)
            left_flank_batch = None
            right_flank_batch = None
            if (
                left_flank_indices is not None
                and right_flank_indices is not None
                and left_flank_embeddings is not None
                and right_flank_embeddings is not None
            ):
                left_flank_batch = torch.from_numpy(
                    left_flank_embeddings[left_flank_indices[start:stop]]
                ).to(device)
                right_flank_batch = torch.from_numpy(
                    right_flank_embeddings[right_flank_indices[start:stop]]
                ).to(device)
            logits[start:stop] = (
                _call_classifier(
                    model,
                    allele_batch,
                    peptide_batch,
                    left_flank_embeddings=left_flank_batch,
                    right_flank_embeddings=right_flank_batch,
                )
                .cpu()
                .numpy()
            )

    return logits


def _load_binding_classifier_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cuda",
    use_pseudo: bool | None = None,
    input_validator: Callable[[dict[str, Any]], None] | None = None,
) -> LoadedBindingClassifier:
    """Load a checkpoint, optionally validating input before building encoders."""

    device = _resolve_device(device)
    if (
        Path(checkpoint_path).resolve()
        == (Path(FENNOMIXMHC_MODEL_DIR) / "binding_classifier.pt").resolve()
    ):
        from .model_assets import ensure_assets

        ensure_assets(FENNOMIXMHC_MODEL_DIR, ["binding_classifier.pt"])
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    config = checkpoint.get("config", {})
    if input_validator is not None:
        input_validator(config)

    resolved_use_pseudo = config.get("use_pseudo", False)
    if use_pseudo is not None:
        resolved_use_pseudo = use_pseudo

    hidden_dims = tuple(config.get("hidden_dims", [512, 128]))
    dropout = float(config.get("dropout", 0.2))
    embedding_dim = int(config.get("embedding_dim", D_MODEL))
    use_flanks = bool(config.get("use_flanks", False))
    left_flank_column = str(config.get("left_flank_column", "left"))
    right_flank_column = str(config.get("right_flank_column", "right"))
    separate_flank_encoder = bool(config.get("separate_flank_encoder", False))

    model = PairClassifierHead(
        embedding_dim=embedding_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        use_flanks=use_flanks,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    peptide_encoder = None
    if "peptide_encoder_state_dict" in checkpoint:
        peptide_encoder = _load_frozen_peptide_encoder(
            device=device,
            use_pseudo=resolved_use_pseudo,
        )
        peptide_encoder.load_state_dict(checkpoint["peptide_encoder_state_dict"])
        peptide_encoder.to(device)
        peptide_encoder.eval()

    flank_encoder = None
    if separate_flank_encoder:
        flank_encoder = _load_frozen_peptide_encoder(
            device=device,
            use_pseudo=resolved_use_pseudo,
        )
        if "flank_encoder_state_dict" in checkpoint:
            flank_encoder.load_state_dict(checkpoint["flank_encoder_state_dict"])
        flank_encoder.to(device)
        flank_encoder.eval()

    hla_encoder = None
    if "hla_encoder_state_dict" in checkpoint:
        hla_encoder = _load_frozen_hla_encoder(
            device=device,
            use_pseudo=resolved_use_pseudo,
        )
        hla_encoder.load_state_dict(checkpoint["hla_encoder_state_dict"])
        hla_encoder.to(device)
        hla_encoder.eval()

    return LoadedBindingClassifier(
        model=model,
        device=device,
        use_pseudo=resolved_use_pseudo,
        embedding_dim=embedding_dim,
        peptide_encoder=peptide_encoder,
        flank_encoder=flank_encoder,
        use_flanks=use_flanks,
        left_flank_column=left_flank_column,
        right_flank_column=right_flank_column,
        hla_encoder=hla_encoder,
        separate_flank_encoder=separate_flank_encoder,
    )


def _validate_prediction_flanks(
    df: pd.DataFrame,
    left_column: str,
    right_column: str,
    allow_empty_boundary_flanks: bool,
) -> None:
    """Reject missing context; retain legacy empty-boundary handling only by opt-in."""
    required = [left_column, right_column]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(
            "This classifier checkpoint requires left and right flank sequences. "
            f"Missing CSV columns: {', '.join(missing)}. Provide `left` and `right` "
            "columns (default names), or specify --left-flank-column and "
            "--right-flank-column (API: left_flank_column/right_flank_column). "
            "Example: fennomix-mhc predict-binding-classifier --dataset-path pairs.csv "
            "--checkpoint-path binding_classifier.pt --out-file predictions.csv. "
            "No distance/rank fallback is performed."
        )
    empty = df[required].isna() | df[required].astype(str).apply(
        lambda column: column.str.strip().eq("")
    )
    if empty.any().any():
        details = "; ".join(
            f"{name}: data rows {', '.join(str(i + 1) for i in np.flatnonzero(empty[name])[:5])}"
            for name in required
            if empty[name].any()
        )
        if not allow_empty_boundary_flanks:
            raise ValueError(
                "This classifier requires non-missing left/right flank information. "
                f"Empty or missing values detected ({details}). Supply the flank "
                "sequences; do not replace unknown context with empty strings. "
                "For confirmed protein boundaries only, explicitly use "
                "--allow-empty-boundary-flanks (API: allow_empty_boundary_flanks=True) "
                "to retain the historical empty-sequence handling. "
                "No distance/rank fallback is performed."
            )
        warnings.warn(
            "Empty flank values are being treated as confirmed protein boundaries "
            "using the historical empty-sequence handling, without added residues. "
            "This opt-in must not be used for unknown or omitted context. "
            f"Affected input: {details}.",
            UserWarning,
            stacklevel=2,
        )


def predict_binding_classifier(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    out_file: str | Path,
    peptide_column: str = "pep",
    allele_column: str = "mhc",
    left_flank_column: str | None = None,
    right_flank_column: str | None = None,
    hla_file_path: str | Path | None = None,
    min_peptide_length: int = 8,
    max_peptide_length: int = 15,
    batch_size: int = 4096,
    embedding_batch_size: int = 4096,
    device: str = "cuda",
    use_pseudo: bool | None = None,
    max_rows: int | None = None,
    allow_empty_boundary_flanks: bool = False,
) -> dict[str, Any]:
    """Score peptide/HLA pairs with a trained binding classifier head.

    The input CSV is preserved row-wise. Unsupported or invalid rows are kept in the
    output with ``classifier_supported=False`` and missing scores.
    Flank-enabled checkpoints require context explicitly; there is no fallback to
    embedding-distance prediction. Explicit column names override checkpoint defaults.
    Empty context is rejected unless the caller confirms protein boundaries via
    ``allow_empty_boundary_flanks=True``, which preserves legacy preprocessing.
    """

    df = pd.read_csv(dataset_path, nrows=max_rows)
    input_validated = False

    def validate_input(config: dict[str, Any]) -> None:
        nonlocal input_validated
        if config.get("use_flanks", False):
            _validate_prediction_flanks(
                df,
                config.get("left_flank_column", "left")
                if left_flank_column is None
                else left_flank_column,
                config.get("right_flank_column", "right")
                if right_flank_column is None
                else right_flank_column,
                allow_empty_boundary_flanks,
            )
        input_validated = True

    loaded = _load_binding_classifier_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        use_pseudo=use_pseudo,
        input_validator=validate_input,
    )
    peptide_encoder = loaded.peptide_encoder
    flank_encoder = loaded.flank_encoder
    hla_encoder = loaded.hla_encoder
    use_flanks = loaded.use_flanks
    if use_flanks:
        left_flank_column = (
            loaded.left_flank_column if left_flank_column is None else left_flank_column
        )
        right_flank_column = (
            loaded.right_flank_column
            if right_flank_column is None
            else right_flank_column
        )
        if not input_validated:
            _validate_prediction_flanks(
                df, left_flank_column, right_flank_column, allow_empty_boundary_flanks
            )
    if peptide_encoder is None:
        peptide_encoder, _, _ = _load_classifier_assets(
            device=loaded.device,
            use_pseudo=loaded.use_pseudo,
        )
    if use_flanks and loaded.separate_flank_encoder and flank_encoder is None:
        flank_encoder = _load_frozen_peptide_encoder(
            device=loaded.device,
            use_pseudo=loaded.use_pseudo,
        )
    hla_df, hla_embeddings = _load_hla_library(
        device=loaded.device,
        use_pseudo=loaded.use_pseudo,
        hla_file_path=hla_file_path,
    )
    allele_lookup = _build_allele_embedding_lookup(hla_df, hla_embeddings)
    result_df = df.copy()
    result_df["sequence"] = (
        result_df[peptide_column].astype(str).str.strip().str.upper()
    )
    result_df["normalized_allele"] = result_df[allele_column].map(normalize_allele_name)
    if use_flanks:
        result_df["left_flank"] = (
            result_df[left_flank_column].fillna("").astype(str).str.strip().str.upper()
        )
        result_df["right_flank"] = (
            result_df[right_flank_column].fillna("").astype(str).str.strip().str.upper()
        )
    result_df["classifier_status"] = "ok"

    peptide_lengths = result_df["sequence"].str.len()
    invalid_sequence = result_df["sequence"].eq("")
    invalid_length = ~peptide_lengths.between(min_peptide_length, max_peptide_length)
    invalid_allele = result_df["normalized_allele"].eq("")
    unsupported_allele = ~result_df["normalized_allele"].isin(allele_lookup)

    result_df.loc[invalid_sequence, "classifier_status"] = "invalid_sequence"
    result_df.loc[~invalid_sequence & invalid_length, "classifier_status"] = (
        "invalid_length"
    )
    result_df.loc[
        ~invalid_sequence & ~invalid_length & invalid_allele, "classifier_status"
    ] = "invalid_allele"
    result_df.loc[
        ~invalid_sequence & ~invalid_length & ~invalid_allele & unsupported_allele,
        "classifier_status",
    ] = "unsupported_allele"

    supported_mask = result_df["classifier_status"].eq("ok")
    result_df["classifier_supported"] = supported_mask
    result_df["classifier_logit"] = np.nan
    result_df["classifier_probability"] = np.nan

    if supported_mask.any():
        supported_df = result_df.loc[
            supported_mask, ["sequence", "normalized_allele"]
        ].copy()
        if use_flanks:
            supported_df["left_flank"] = result_df.loc[
                supported_mask, "left_flank"
            ].values
            supported_df["right_flank"] = result_df.loc[
                supported_mask, "right_flank"
            ].values
        unique_peptides = pd.Index(supported_df["sequence"].unique())
        peptide_to_idx = {peptide: idx for idx, peptide in enumerate(unique_peptides)}

        peptide_embeddings = _embed_unique_peptides(
            peptide_encoder=peptide_encoder,
            peptides=unique_peptides.tolist(),
            embedding_dim=loaded.embedding_dim,
            batch_size=embedding_batch_size,
            device=loaded.device,
            verbose=True,
        )
        left_flank_indices = None
        right_flank_indices = None
        left_flank_embeddings = None
        right_flank_embeddings = None
        if use_flanks:
            unique_left_flanks = pd.Index(supported_df["left_flank"].unique())
            unique_right_flanks = pd.Index(supported_df["right_flank"].unique())
            left_flank_to_idx = {
                flank: idx for idx, flank in enumerate(unique_left_flanks)
            }
            right_flank_to_idx = {
                flank: idx for idx, flank in enumerate(unique_right_flanks)
            }
            flank_embedding_encoder = flank_encoder or peptide_encoder
            left_flank_embeddings = _embed_unique_peptides(
                peptide_encoder=flank_embedding_encoder,
                peptides=unique_left_flanks.tolist(),
                embedding_dim=loaded.embedding_dim,
                batch_size=embedding_batch_size,
                device=loaded.device,
                verbose=True,
            )
            right_flank_embeddings = _embed_unique_peptides(
                peptide_encoder=flank_embedding_encoder,
                peptides=unique_right_flanks.tolist(),
                embedding_dim=loaded.embedding_dim,
                batch_size=embedding_batch_size,
                device=loaded.device,
                verbose=True,
            )
            left_flank_indices = (
                supported_df["left_flank"].map(left_flank_to_idx).to_numpy(np.int64)
            )
            right_flank_indices = (
                supported_df["right_flank"].map(right_flank_to_idx).to_numpy(np.int64)
            )

        unique_alleles = pd.Index(supported_df["normalized_allele"].unique())
        allele_to_idx = {allele: idx for idx, allele in enumerate(unique_alleles)}

        peptide_indices = (
            supported_df["sequence"].map(peptide_to_idx).to_numpy(np.int64)
        )
        allele_indices = (
            supported_df["normalized_allele"].map(allele_to_idx).to_numpy(np.int64)
        )
        if hla_encoder is not None:
            hla_sequence_lookup = _build_allele_sequence_lookup(hla_df)
            missing_sequences = [
                allele for allele in unique_alleles if allele not in hla_sequence_lookup
            ]
            if missing_sequences:
                raise ValueError(
                    "Missing HLA protein sequences required for HLA encoder scoring: "
                    + ", ".join(missing_sequences[:10])
                )
            hla_esm_lookup = _compute_hla_esm_features(
                {allele: hla_sequence_lookup[allele] for allele in unique_alleles},
                device=loaded.device,
            )
            selected_hla_esm_embeddings = _pad_hla_esm_features(
                [hla_esm_lookup[allele] for allele in unique_alleles]
            )
            logits = _predict_classifier_logits_with_hla_encoder(
                model=loaded.model,
                hla_encoder=hla_encoder,
                peptide_indices=peptide_indices,
                allele_indices=allele_indices,
                peptide_embeddings=peptide_embeddings,
                hla_esm_embeddings=selected_hla_esm_embeddings,
                left_flank_indices=left_flank_indices,
                right_flank_indices=right_flank_indices,
                left_flank_embeddings=left_flank_embeddings,
                right_flank_embeddings=right_flank_embeddings,
                batch_size=batch_size,
                device=loaded.device,
            )
        else:
            selected_hla_embeddings = np.stack(
                [allele_lookup[allele] for allele in unique_alleles],
                axis=0,
            ).astype(np.float32)
            logits = _predict_classifier_logits(
                model=loaded.model,
                peptide_indices=peptide_indices,
                allele_indices=allele_indices,
                peptide_embeddings=peptide_embeddings,
                allele_embeddings=selected_hla_embeddings,
                left_flank_indices=left_flank_indices,
                right_flank_indices=right_flank_indices,
                left_flank_embeddings=left_flank_embeddings,
                right_flank_embeddings=right_flank_embeddings,
                batch_size=batch_size,
                device=loaded.device,
            )
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        result_df.loc[supported_mask, "classifier_logit"] = logits
        result_df.loc[supported_mask, "classifier_probability"] = probabilities

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_file, index=False)

    status_counts = result_df["classifier_status"].value_counts().to_dict()
    summary = {
        "dataset_path": str(dataset_path),
        "checkpoint_path": str(checkpoint_path),
        "out_file": str(out_file),
        "device": loaded.device,
        "use_pseudo": loaded.use_pseudo,
        "total_rows": len(result_df),
        "supported_rows": int(supported_mask.sum()),
        "status_counts": status_counts,
        "peptide_column": peptide_column,
        "allele_column": allele_column,
        "hla_file_path": None if hla_file_path is None else str(hla_file_path),
        "min_peptide_length": min_peptide_length,
        "max_peptide_length": max_peptide_length,
        "max_rows": max_rows,
    }
    logging.info(
        "Saved classifier predictions to `%s` with %d/%d supported rows.",
        out_file,
        int(supported_mask.sum()),
        len(result_df),
    )
    return summary


def train_binding_classifier(
    dataset_path: str | Path,
    out_folder: str | Path,
    validation_dataset_path: str | Path | None = None,
    validation_fraction: float = 0.05,
    batch_size: int = 4096,
    embedding_batch_size: int = 4096,
    epochs: int = 5,
    head_learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    dropout: float = 0.2,
    hidden_dims: tuple[int, ...] = (512, 128),
    min_peptide_length: int = 8,
    max_peptide_length: int = 15,
    random_state: int = 42,
    device: str = "cuda",
    use_pseudo: bool = False,
    hla_file_path: str | Path | None = None,
    use_flanks: bool = False,
    left_flank_column: str = "left",
    right_flank_column: str = "right",
    separate_flank_encoder: bool = False,
    fine_tune_peptide_encoder: bool = False,
    fine_tune_flank_encoder: bool = False,
    fine_tune_hla_encoder: bool = False,
    init_peptide_encoder_from_pretrained: bool = True,
    init_flank_encoder_from_pretrained: bool = True,
    peptide_encoder_learning_rate: float = 1e-5,
    flank_encoder_learning_rate: float = 1e-5,
    hla_encoder_learning_rate: float = 5e-6,
    resume_checkpoint_path: str | Path | None = None,
    num_workers: int = 0,
    max_rows: int | None = None,
    pos_weight: float | None = None,
    scheduler: str = "none",
    scheduler_warmup_fraction: float = 0.05,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    learning_rate: float | None = None,
    encoder_learning_rate: float | None = None,
) -> dict[str, Any]:
    """Train the head with fixed embeddings by default or explicitly fine-tune encoders.

    Peptide, separate flank, and downstream HLA encoders can be unfrozen by their
    respective fine-tuning flags. Upstream ESM features remain frozen.
    """

    if learning_rate is not None:
        head_learning_rate = learning_rate
    if encoder_learning_rate is not None:
        peptide_encoder_learning_rate = encoder_learning_rate

    out_folder = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    try:
        from peptdeep.utils import set_logger

        set_logger(
            log_file_name=str(out_folder / global_settings["log_file_name"]),
            log_level=global_settings["log_level"].lower(),
        )
    except ModuleNotFoundError:
        logging.basicConfig(level=logging.INFO)

    device = _resolve_device(device)
    logging.info("Preparing classifier training data from `%s` ...", dataset_path)
    prepared = prepare_binding_classifier_data(
        dataset_path=dataset_path,
        validation_dataset_path=validation_dataset_path,
        embedding_batch_size=embedding_batch_size,
        device=device,
        use_pseudo=use_pseudo,
        hla_file_path=hla_file_path,
        use_flanks=use_flanks,
        left_flank_column=left_flank_column,
        right_flank_column=right_flank_column,
        separate_flank_encoder=separate_flank_encoder,
        fine_tune_peptide_encoder=fine_tune_peptide_encoder,
        fine_tune_hla_encoder=fine_tune_hla_encoder,
        init_peptide_encoder_from_pretrained=init_peptide_encoder_from_pretrained,
        init_flank_encoder_from_pretrained=init_flank_encoder_from_pretrained,
        validation_fraction=validation_fraction,
        random_state=random_state,
        min_peptide_length=min_peptide_length,
        max_peptide_length=max_peptide_length,
        max_rows=max_rows,
    )

    model = PairClassifierHead(
        embedding_dim=prepared.allele_embeddings.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
        use_flanks=prepared.use_flanks,
    ).to(device)
    peptide_encoder = prepared.peptide_encoder
    flank_encoder = prepared.flank_encoder
    hla_encoder = prepared.hla_encoder

    if resume_checkpoint_path is not None:
        resumed = _load_binding_classifier_checkpoint(
            checkpoint_path=resume_checkpoint_path,
            device=device,
            use_pseudo=use_pseudo,
        )
        model.load_state_dict(resumed.model.state_dict())
        if fine_tune_peptide_encoder and resumed.peptide_encoder is not None:
            peptide_encoder.load_state_dict(resumed.peptide_encoder.state_dict())
        if (
            fine_tune_flank_encoder
            and resumed.flank_encoder is not None
            and flank_encoder is not None
        ):
            flank_encoder.load_state_dict(resumed.flank_encoder.state_dict())
        if fine_tune_hla_encoder and resumed.hla_encoder is not None:
            hla_encoder.load_state_dict(resumed.hla_encoder.state_dict())

    if pos_weight is None:
        positive_fraction = prepared.train_positive_fraction
        if positive_fraction <= 0:
            pos_weight = 1.0
        else:
            pos_weight = (1.0 - positive_fraction) / positive_fraction

    if fine_tune_flank_encoder and not (use_flanks and separate_flank_encoder):
        raise ValueError(
            "fine_tune_flank_encoder requires use_flanks=True and separate_flank_encoder=True."
        )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    if fine_tune_peptide_encoder and fine_tune_hla_encoder:
        if peptide_encoder is None:
            raise ValueError("Joint fine-tuning requires a loaded peptide encoder.")
        if hla_encoder is None or prepared.hla_esm_embeddings is None:
            raise ValueError(
                "Joint fine-tuning requires cached HLA ESM embeddings and a loaded HLA encoder."
            )
        for param in peptide_encoder.parameters():
            param.requires_grad = True
        if flank_encoder is not None:
            for param in flank_encoder.parameters():
                param.requires_grad = fine_tune_flank_encoder
        for param in hla_encoder.parameters():
            param.requires_grad = True
        peptide_encoder.to(device)
        if flank_encoder is not None:
            flank_encoder.to(device)
        hla_encoder.to(device)
        optim_groups: list[dict[str, Any]] = [
            {"params": model.parameters(), "lr": head_learning_rate},
            {
                "params": peptide_encoder.parameters(),
                "lr": peptide_encoder_learning_rate,
            },
            {"params": hla_encoder.parameters(), "lr": hla_encoder_learning_rate},
        ]
        if fine_tune_flank_encoder and flank_encoder is not None:
            optim_groups.append(
                {
                    "params": flank_encoder.parameters(),
                    "lr": flank_encoder_learning_rate,
                }
            )
        optimizer = torch.optim.Adam(optim_groups, weight_decay=weight_decay)
    elif fine_tune_peptide_encoder:
        if peptide_encoder is None:
            raise ValueError(
                "fine_tune_peptide_encoder requires a loaded peptide encoder."
            )
        for param in peptide_encoder.parameters():
            param.requires_grad = True
        peptide_encoder.to(device)
        optim_groups = [
            {"params": model.parameters(), "lr": head_learning_rate},
            {
                "params": peptide_encoder.parameters(),
                "lr": peptide_encoder_learning_rate,
            },
        ]
        if flank_encoder is not None:
            for param in flank_encoder.parameters():
                param.requires_grad = fine_tune_flank_encoder
            flank_encoder.to(device)
            if fine_tune_flank_encoder:
                optim_groups.append(
                    {
                        "params": flank_encoder.parameters(),
                        "lr": flank_encoder_learning_rate,
                    }
                )
            else:
                flank_encoder.eval()
        optimizer = torch.optim.Adam(optim_groups, weight_decay=weight_decay)
    elif fine_tune_hla_encoder:
        if hla_encoder is None or prepared.hla_esm_embeddings is None:
            raise ValueError(
                "fine_tune_hla_encoder requires cached HLA ESM embeddings and a loaded HLA encoder."
            )
        for param in hla_encoder.parameters():
            param.requires_grad = True
        hla_encoder.to(device)
        optimizer = torch.optim.Adam(
            [
                {"params": model.parameters(), "lr": head_learning_rate},
                {"params": hla_encoder.parameters(), "lr": hla_encoder_learning_rate},
            ],
            weight_decay=weight_decay,
        )
    else:
        if peptide_encoder is not None:
            for param in peptide_encoder.parameters():
                param.requires_grad = False
            peptide_encoder.eval()
        if flank_encoder is not None:
            for param in flank_encoder.parameters():
                param.requires_grad = False
            flank_encoder.eval()
        if hla_encoder is not None:
            for param in hla_encoder.parameters():
                param.requires_grad = False
            hla_encoder.eval()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=head_learning_rate,
            weight_decay=weight_decay,
        )

    train_loader = DataLoader(
        prepared.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device != "cpu",
    )
    val_loader = DataLoader(
        prepared.val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device != "cpu",
    )

    lr_scheduler = _build_lr_scheduler(
        optimizer=optimizer,
        scheduler_name=scheduler,
        total_steps=len(train_loader) * epochs,
        warmup_fraction=scheduler_warmup_fraction,
    )

    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_score = float("-inf")
    epochs_completed = 0
    bad_epoch_count = 0

    for epoch in range(1, epochs + 1):
        epochs_completed = epoch
        if fine_tune_peptide_encoder and fine_tune_hla_encoder:
            train_metrics = _run_classifier_epoch_with_encoders(
                model,
                peptide_encoder,
                flank_encoder,
                hla_encoder,
                train_loader,
                prepared.hla_esm_embeddings,
                criterion,
                device,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                collect_ranking_metrics=False,
            )
            val_metrics = _run_classifier_epoch_with_encoders(
                model,
                peptide_encoder,
                flank_encoder,
                hla_encoder,
                val_loader,
                prepared.hla_esm_embeddings,
                criterion,
                device,
                optimizer=None,
                scheduler=None,
                collect_ranking_metrics=True,
            )
        elif fine_tune_peptide_encoder:
            train_metrics = _run_classifier_epoch_with_peptide_encoder(
                model,
                peptide_encoder,
                flank_encoder,
                train_loader,
                prepared.allele_embeddings,
                criterion,
                device,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                collect_ranking_metrics=False,
            )
            val_metrics = _run_classifier_epoch_with_peptide_encoder(
                model,
                peptide_encoder,
                flank_encoder,
                val_loader,
                prepared.allele_embeddings,
                criterion,
                device,
                optimizer=None,
                scheduler=None,
                collect_ranking_metrics=True,
            )
        elif fine_tune_hla_encoder:
            train_metrics = _run_classifier_epoch_with_hla_encoder(
                model,
                hla_encoder,
                train_loader,
                prepared.peptide_embeddings,
                prepared.hla_esm_embeddings,
                prepared.left_flank_embeddings,
                prepared.right_flank_embeddings,
                criterion,
                device,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                collect_ranking_metrics=False,
            )
            val_metrics = _run_classifier_epoch_with_hla_encoder(
                model,
                hla_encoder,
                val_loader,
                prepared.peptide_embeddings,
                prepared.hla_esm_embeddings,
                prepared.left_flank_embeddings,
                prepared.right_flank_embeddings,
                criterion,
                device,
                optimizer=None,
                scheduler=None,
                collect_ranking_metrics=True,
            )
        else:
            train_metrics = _run_classifier_epoch(
                model,
                train_loader,
                prepared.peptide_embeddings,
                prepared.allele_embeddings,
                prepared.left_flank_embeddings,
                prepared.right_flank_embeddings,
                criterion,
                device,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                collect_ranking_metrics=False,
            )
            val_metrics = _run_classifier_epoch(
                model,
                val_loader,
                prepared.peptide_embeddings,
                prepared.allele_embeddings,
                prepared.left_flank_embeddings,
                prepared.right_flank_embeddings,
                criterion,
                device,
                optimizer=None,
                scheduler=None,
                collect_ranking_metrics=True,
            )

        logging.info(
            "[Epoch=%d] train_loss=%.5f train_acc=%.4f val_loss=%.5f val_acc=%.4f val_auroc=%.4f val_ap=%.4f",
            epoch,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics.get("auroc", float("nan")),
            val_metrics.get("average_precision", float("nan")),
        )

        current_score = val_metrics.get("average_precision", float("-inf"))
        if np.isnan(current_score):
            current_score = -val_metrics["loss"]
        if current_score > best_score + early_stopping_min_delta:
            best_score = current_score
            best_epoch = epoch
            bad_epoch_count = 0
            best_metrics = {
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": {
                    "hidden_dims": list(hidden_dims),
                    "dropout": dropout,
                    "embedding_dim": model.embedding_dim,
                    "use_pseudo": use_pseudo,
                    "hla_file_path": None
                    if hla_file_path is None
                    else str(hla_file_path),
                    "validation_dataset_path": (
                        None
                        if validation_dataset_path is None
                        else str(validation_dataset_path)
                    ),
                    "use_flanks": use_flanks,
                    "left_flank_column": left_flank_column,
                    "right_flank_column": right_flank_column,
                    "separate_flank_encoder": separate_flank_encoder,
                    "fine_tune_peptide_encoder": fine_tune_peptide_encoder,
                    "fine_tune_flank_encoder": fine_tune_flank_encoder,
                    "init_peptide_encoder_from_pretrained": init_peptide_encoder_from_pretrained,
                    "init_flank_encoder_from_pretrained": init_flank_encoder_from_pretrained,
                    "head_learning_rate": head_learning_rate,
                    "peptide_encoder_learning_rate": peptide_encoder_learning_rate,
                    "flank_encoder_learning_rate": flank_encoder_learning_rate,
                    "fine_tune_hla_encoder": fine_tune_hla_encoder,
                    "hla_encoder_learning_rate": hla_encoder_learning_rate,
                    "learning_rate": head_learning_rate,
                    "encoder_learning_rate": peptide_encoder_learning_rate,
                    "scheduler": scheduler,
                    "scheduler_warmup_fraction": scheduler_warmup_fraction,
                    "early_stopping_patience": early_stopping_patience,
                    "early_stopping_min_delta": early_stopping_min_delta,
                },
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
            }
            if fine_tune_peptide_encoder:
                checkpoint["peptide_encoder_state_dict"] = peptide_encoder.state_dict()
            if fine_tune_flank_encoder and flank_encoder is not None:
                checkpoint["flank_encoder_state_dict"] = flank_encoder.state_dict()
            if fine_tune_hla_encoder:
                checkpoint["hla_encoder_state_dict"] = hla_encoder.state_dict()
            torch.save(checkpoint, out_folder / "binding_classifier.pt")
        else:
            bad_epoch_count += 1
            if (
                early_stopping_patience is not None
                and early_stopping_patience >= 0
                and bad_epoch_count >= early_stopping_patience
            ):
                logging.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, best score=%.6f).",
                    epoch,
                    best_epoch,
                    best_score,
                )
                break

    summary = {
        "dataset_path": str(dataset_path),
        "out_folder": str(out_folder),
        "device": device,
        "use_pseudo": use_pseudo,
        "hla_file_path": None if hla_file_path is None else str(hla_file_path),
        "validation_dataset_path": (
            None if validation_dataset_path is None else str(validation_dataset_path)
        ),
        "use_flanks": use_flanks,
        "left_flank_column": left_flank_column,
        "right_flank_column": right_flank_column,
        "separate_flank_encoder": separate_flank_encoder,
        "fine_tune_peptide_encoder": fine_tune_peptide_encoder,
        "fine_tune_flank_encoder": fine_tune_flank_encoder,
        "fine_tune_hla_encoder": fine_tune_hla_encoder,
        "init_peptide_encoder_from_pretrained": init_peptide_encoder_from_pretrained,
        "init_flank_encoder_from_pretrained": init_flank_encoder_from_pretrained,
        "head_learning_rate": head_learning_rate,
        "peptide_encoder_learning_rate": peptide_encoder_learning_rate,
        "flank_encoder_learning_rate": flank_encoder_learning_rate,
        "hla_encoder_learning_rate": hla_encoder_learning_rate,
        "learning_rate": head_learning_rate,
        "encoder_learning_rate": peptide_encoder_learning_rate,
        "resume_checkpoint_path": (
            None if resume_checkpoint_path is None else str(resume_checkpoint_path)
        ),
        "epochs": epochs,
        "batch_size": batch_size,
        "embedding_batch_size": embedding_batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "hidden_dims": list(hidden_dims),
        "validation_fraction": validation_fraction,
        "random_state": random_state,
        "min_peptide_length": min_peptide_length,
        "max_peptide_length": max_peptide_length,
        "max_rows": max_rows,
        "pos_weight": pos_weight,
        "scheduler": scheduler,
        "scheduler_warmup_fraction": scheduler_warmup_fraction,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "epochs_completed": epochs_completed,
        "total_rows": prepared.total_rows,
        "supported_rows": prepared.supported_rows,
        "dropped_rows": prepared.dropped_rows,
        "train_rows": len(prepared.train_dataset),
        "val_rows": len(prepared.val_dataset),
        "unique_peptides": prepared.unique_peptides,
        "unique_alleles": prepared.unique_alleles,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
    }
    with open(
        out_folder / "binding_classifier_metrics.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)

    return summary
