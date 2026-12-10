"""Offline interface contracts; real checkpoint/golden checks run separately."""

import numpy as np
import pandas as pd
import pytest
import torch
from click.testing import CliRunner

from fennomix_mhc import binding_classifier as bc
from fennomix_mhc import pipeline_api as api
from fennomix_mhc.cli import run


@pytest.fixture
def flank_assets(tmp_path, monkeypatch):
    class Head(torch.nn.Module):
        def forward(self, hla, peptide, left_flank_embeddings, right_flank_embeddings):
            return (hla * peptide + left_flank_embeddings + right_flank_embeddings).sum(
                dim=-1
            )

    loaded = bc.LoadedBindingClassifier(
        model=Head(),
        device="cpu",
        use_pseudo=False,
        embedding_dim=2,
        peptide_encoder=object(),
        use_flanks=True,
    )
    monkeypatch.setattr(bc, "_load_binding_classifier_checkpoint", lambda **kw: loaded)
    monkeypatch.setattr(
        bc,
        "_load_hla_library",
        lambda **kw: (
            pd.DataFrame({"allele": ["A02_01"]}),
            np.array([[1, 0]], dtype=np.float32),
        ),
    )
    embeddings = {
        "SIINFEKL": [1, 0],
        "AA": [0, 1],
        "GG": [1, 1],
        "CC": [2, 0],
        "": [0, 0],
    }
    monkeypatch.setattr(
        bc,
        "_embed_unique_peptides",
        lambda peptides, **kw: np.asarray(
            [embeddings[p] for p in peptides], dtype=np.float32
        ),
    )

    def no_fallback(*args, **kwargs):
        raise AssertionError("Classifier must not fall back to a distance/rank API")

    for name in ("predict_epitopes_for_mhc", "predict_mhc_binders_for_epitopes"):
        monkeypatch.setattr(api, name, no_fallback)
    checkpoint = tmp_path / "custom.pt"
    checkpoint.write_bytes(b"synthetic fixture, loading is mocked")
    return loaded, checkpoint


def write_pairs(tmp_path, **flanks):
    path = tmp_path / "pairs.csv"
    pd.DataFrame({"mhc": ["HLA-A*02:01"], "pep": ["SIINFEKL"], **flanks}).to_csv(
        path, index=False
    )
    return path


@pytest.mark.parametrize("columns", [{}, {"left": ["AA"]}, {"right": ["GG"]}])
def test_missing_flank_columns_fail_before_scoring(
    tmp_path, monkeypatch, flank_assets, columns
):
    _, checkpoint = flank_assets

    def forbidden(**kwargs):
        raise AssertionError("Input validation must precede library/scoring work")

    monkeypatch.setattr(bc, "_load_hla_library", forbidden)
    output = tmp_path / "output.csv"
    with pytest.raises(ValueError, match="requires left and right flank sequences"):
        api.predict_binding_classifier(
            write_pairs(tmp_path, **columns), checkpoint, output, device="cpu"
        )
    assert not output.exists()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("value", [None, "", "  ", np.nan])
def test_missing_flank_values_rejected_without_fallback(
    tmp_path, flank_assets, side, value
):
    _, checkpoint = flank_assets
    columns = {"left": ["AA"], "right": ["GG"]}
    columns[side] = [value]
    output = tmp_path / "output.csv"
    with pytest.raises(ValueError, match="non-missing left/right flank information"):
        api.predict_binding_classifier(
            write_pairs(tmp_path, **columns), checkpoint, output, device="cpu"
        )
    assert not output.exists()


def test_complete_flanks_return_one_scalar_probability(tmp_path, flank_assets):
    _, checkpoint = flank_assets
    output = tmp_path / "output.csv"
    api.predict_binding_classifier(
        write_pairs(tmp_path, left=["AA"], right=["GG"]),
        checkpoint,
        output,
        device="cpu",
    )
    result = pd.read_csv(output)
    assert result["classifier_probability"].shape == (1,)
    np.testing.assert_allclose(result["classifier_logit"], [4.0])
    np.testing.assert_allclose(
        result["classifier_probability"], torch.sigmoid(torch.tensor(4.0)).item()
    )
    assert "best_allele_rank" not in result


def test_explicit_columns_override_saved_names_in_api(tmp_path, flank_assets):
    loaded, checkpoint = flank_assets
    loaded.left_flank_column = "saved_left"
    loaded.right_flank_column = "saved_right"
    output = tmp_path / "output.csv"
    api.predict_binding_classifier(
        write_pairs(tmp_path, n_flank=["AA"], c_flank=["GG"]),
        checkpoint,
        output,
        left_flank_column="n_flank",
        right_flank_column="c_flank",
        device="cpu",
    )
    assert pd.read_csv(output)["classifier_logit"].tolist() == [4.0]


def test_omitted_columns_retain_saved_defaults(tmp_path, flank_assets):
    loaded, checkpoint = flank_assets
    loaded.left_flank_column = "saved_left"
    loaded.right_flank_column = "saved_right"
    output = tmp_path / "output.csv"
    api.predict_binding_classifier(
        write_pairs(tmp_path, saved_left=["AA"], saved_right=["GG"]),
        checkpoint,
        output,
        device="cpu",
    )
    assert pd.read_csv(output)["classifier_logit"].tolist() == [4.0]


def test_single_column_override_and_explicit_standard_names(tmp_path, flank_assets):
    loaded, checkpoint = flank_assets
    loaded.left_flank_column = "saved_left"
    loaded.right_flank_column = "saved_right"
    output = tmp_path / "output.csv"
    api.predict_binding_classifier(
        write_pairs(tmp_path, left=["AA"], saved_right=["GG"]),
        checkpoint,
        output,
        left_flank_column="left",
        device="cpu",
    )
    assert pd.read_csv(output)["classifier_logit"].tolist() == [4.0]


def test_boundary_opt_in_is_explicit_warns_and_does_not_add_residues(
    tmp_path, flank_assets
):
    _, checkpoint = flank_assets
    output = tmp_path / "output.csv"
    with pytest.warns(UserWarning, match="without added residues"):
        api.predict_binding_classifier(
            write_pairs(tmp_path, left=[""], right=["GG"]),
            checkpoint,
            output,
            device="cpu",
            allow_empty_boundary_flanks=True,
        )
    # Empty context is passed unchanged to the embedding fixture, not padded with G.
    assert pd.read_csv(output)["classifier_logit"].tolist() == [3.0]


def test_boundary_opt_in_never_supplies_missing_columns(tmp_path, flank_assets):
    _, checkpoint = flank_assets
    with pytest.raises(ValueError, match="Missing CSV columns"):
        api.predict_binding_classifier(
            write_pairs(tmp_path),
            checkpoint,
            tmp_path / "out.csv",
            device="cpu",
            allow_empty_boundary_flanks=True,
        )


def test_cli_custom_columns_are_effective(tmp_path, flank_assets):
    loaded, checkpoint = flank_assets
    loaded.left_flank_column = "saved_left"
    loaded.right_flank_column = "saved_right"
    path = write_pairs(tmp_path, n_flank=["AA"], c_flank=["GG"])
    output = tmp_path / "output.csv"
    result = CliRunner().invoke(
        run,
        [
            "predict-binding-classifier",
            "--dataset-path",
            str(path),
            "--checkpoint-path",
            str(checkpoint),
            "--out-file",
            str(output),
            "--left-flank-column",
            "n_flank",
            "--right-flank-column",
            "c_flank",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert pd.read_csv(output)["classifier_logit"].tolist() == [4.0]


def test_cli_missing_flanks_has_friendly_error_and_no_output(tmp_path, flank_assets):
    _, checkpoint = flank_assets
    path = write_pairs(tmp_path)
    output = tmp_path / "output.csv"
    result = CliRunner().invoke(
        run,
        [
            "predict-binding-classifier",
            "--dataset-path",
            str(path),
            "--checkpoint-path",
            str(checkpoint),
            "--out-file",
            str(output),
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert "left" in result.output and "right" in result.output
    assert "--left-flank-column" in result.output
    assert "No distance/rank fallback" in result.output
    assert "KeyError" not in result.output
    assert not output.exists()


def test_training_cli_defaults_not_changed():
    params = {p.name: p for p in run.commands["train-binding-classifier"].params}
    assert params["left_flank_column"].default == "left"
    assert params["right_flank_column"].default == "right"
    assert "allow_empty_boundary_flanks" not in params


def test_missing_context_rejected_before_encoder_construction(tmp_path, monkeypatch):
    checkpoint = tmp_path / "config_only.pt"
    torch.save({"config": {"use_flanks": True}}, checkpoint)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Missing context must be rejected before building encoders"
        )

    monkeypatch.setattr(bc, "_load_frozen_peptide_encoder", forbidden)
    monkeypatch.setattr(bc, "_load_classifier_assets", forbidden)
    monkeypatch.setattr(bc, "PairClassifierHead", forbidden)
    with pytest.raises(ValueError, match="Missing CSV columns"):
        api.predict_binding_classifier(
            write_pairs(tmp_path), checkpoint, tmp_path / "output.csv", device="cpu"
        )


@pytest.mark.parametrize("fine_tune", [False, True])
def test_existing_training_api_delegates_explicit_options(
    tmp_path, monkeypatch, fine_tune
):
    captured = {}
    expected = {"status": "synthetic delegation fixture, no training run"}

    def implementation(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(api, "_train_binding_classifier", implementation)
    actual = api.train_binding_classifier(
        dataset_path=tmp_path / "labeled_pairs.csv",
        out_folder=tmp_path / "training",
        device="cpu",
        use_flanks=True,
        separate_flank_encoder=True,
        fine_tune_peptide_encoder=fine_tune,
        fine_tune_flank_encoder=fine_tune,
        fine_tune_hla_encoder=fine_tune,
    )
    assert actual is expected
    for name in (
        "fine_tune_peptide_encoder",
        "fine_tune_flank_encoder",
        "fine_tune_hla_encoder",
    ):
        assert captured[name] is fine_tune
    assert captured["use_flanks"] and captured["separate_flank_encoder"]
    assert captured["left_flank_column"] == "left"
    assert captured["right_flank_column"] == "right"


@pytest.mark.parametrize("fine_tune", [False, True])
def test_existing_training_cli_delegates_without_prediction(
    tmp_path, monkeypatch, fine_tune
):
    captured = {}

    def train(**kwargs):
        captured.update(kwargs)

    def forbidden(**kwargs):
        raise AssertionError("Training selection must not dispatch to prediction")

    monkeypatch.setattr(api, "train_binding_classifier", train)
    monkeypatch.setattr(api, "predict_binding_classifier", forbidden)
    path = write_pairs(tmp_path, n_flank=["AA"], c_flank=["GG"])
    options = [
        "train-binding-classifier",
        "--dataset-path",
        str(path),
        "--out-folder",
        str(tmp_path / "training"),
        "--device",
        "cpu",
        "--use-flanks",
        "--separate-flank-encoder",
        "--left-flank-column",
        "n_flank",
        "--right-flank-column",
        "c_flank",
    ]
    if fine_tune:
        options += [
            "--fine-tune-peptide-encoder",
            "--fine-tune-flank-encoder",
            "--fine-tune-hla-encoder",
        ]
    result = CliRunner().invoke(run, options)
    assert result.exit_code == 0, (result.output, result.exception)
    for name in (
        "fine_tune_peptide_encoder",
        "fine_tune_flank_encoder",
        "fine_tune_hla_encoder",
    ):
        assert captured[name] is fine_tune
    assert captured["left_flank_column"] == "n_flank"
    assert captured["right_flank_column"] == "c_flank"
    assert captured["hidden_dims"] == (512, 128)
