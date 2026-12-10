"""Offline engineering checks, with synthetic bytes rather than model downloads."""

import hashlib
import io

import pytest
from click.testing import CliRunner

from fennomix_mhc.cli import run
from fennomix_mhc.model_assets import asset_checksums, ensure_assets


def test_known_asset_hashes_are_full_sha256():
    hashes = asset_checksums()
    assert len(hashes) == 4
    assert all(len(h) == 64 and int(h, 16) for h in hashes.values())


def test_offline_asset_validation_and_missing(tmp_path):
    data = b"synthetic-asset"
    (tmp_path / "small.bin").write_bytes(data)
    checks = {"small.bin": hashlib.sha256(data).hexdigest()}
    result = ensure_assets(
        tmp_path, ["small.bin"], "https://invalid.test", offline=True, checksums=checks
    )
    assert result["small.bin"].read_bytes() == data
    with pytest.raises(FileNotFoundError, match="Offline"):
        ensure_assets(tmp_path, ["absent.bin"], "https://invalid.test", offline=True)


def test_cache_hash_mismatch_never_overwrites(tmp_path):
    path = tmp_path / "bad.bin"
    path.write_bytes(b"original")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        ensure_assets(
            tmp_path,
            [path.name],
            "https://invalid.test",
            checksums={path.name: "0" * 64},
        )
    assert path.read_bytes() == b"original"


def test_atomic_download_and_integrity_failure(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return "https://example.invalid/test.bin"

    data = b"synthetic bytes, not a checkpoint"
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(data))
    expected = hashlib.sha256(data).hexdigest()
    ensure_assets(
        tmp_path,
        ["test.bin"],
        "https://example.invalid",
        checksums={"test.bin": expected},
        offline=False,
    )
    assert (tmp_path / "test.bin").read_bytes() == data
    with pytest.raises(ValueError, match="SHA256"):
        ensure_assets(
            tmp_path,
            ["bad.bin"],
            "https://example.invalid",
            checksums={"bad.bin": "0" * 64},
            offline=False,
        )
    assert not (tmp_path / "bad.bin").exists()
    assert not list(tmp_path.glob(".asset-*"))


def test_insecure_download_and_path_escape_rejected(tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        ensure_assets(
            tmp_path,
            ["a.bin"],
            "http://invalid.test",
            offline=False,
            checksums={"a.bin": "0" * 64},
        )
    with pytest.raises(ValueError, match="basename"):
        ensure_assets(tmp_path, ["../escape.bin"], "https://invalid.test", offline=True)


def test_all_cli_help_commands_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Help must not open a network connection")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    runner = CliRunner()
    assert runner.invoke(run, ["--help"]).exit_code == 0
    expected_old = {
        "check",
        "embed-proteins",
        "embed-peptides",
        "predict-epitopes-for-mhc",
        "predict-mhc-binders-for-epitopes",
        "deconvolute-peptides",
        "deconvolute-and-predict-peptides",
    }
    assert expected_old <= set(run.commands)
    assert {"train-binding-classifier", "predict-binding-classifier"} <= set(
        run.commands
    )
    for name in run.commands:
        result = runner.invoke(run, [name, "--help"])
        assert result.exit_code == 0, (name, result.output)


def test_model_dir_argument_honored(tmp_path):
    from fennomix_mhc.constants._const import global_settings
    from fennomix_mhc.pipeline_api import _download_pretrained_models

    name = global_settings["background_fasta"]
    (tmp_path / name).write_text(">synthetic\nSIINFEKL\n")
    with pytest.warns(UserWarning, match="No verified"):
        paths = _download_pretrained_models(
            model_dir=tmp_path, required_keys=["background_fasta"], offline=True
        )
    assert paths[name] == tmp_path / name
