"""Versioned release assets and fail-closed local cache validation."""

import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import warnings
from pathlib import Path


def _metadata(name):
    with (Path(__file__).parent / "constants" / name).open(encoding="utf8") as f:
        return json.load(f)


def asset_checksums():
    return _metadata("asset_checksums.json")


def release_base_url(version=None, base_url=None):
    """Build a fixed-version URL; the proposed release is not published yet."""
    version = (
        version
        or os.environ.get("FENNOMIX_MHC_MODEL_VERSION")
        or _metadata("model_release.json")["candidate_tag"]
    )
    if not re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-.][A-Za-z0-9.-]+)?", version):
        raise ValueError(
            "Select a fixed model version, not latest or a mutable branch."
        )
    override = base_url or os.environ.get("FENNOMIX_MHC_RELEASE_BASE_URL")
    url = (
        override
        or f"https://github.com/FennOmix/FennOmix.MHC/releases/download/{version}"
    )
    if "latest" in urllib.parse.urlparse(url).path.split("/"):
        raise ValueError("Mutable latest model URLs are not supported.")
    return url.rstrip("/")


def offline_mode(offline=None):
    return (
        os.environ.get("FENNOMIX_MHC_OFFLINE", "0").lower() in {"1", "true", "yes"}
        if offline is None
        else bool(offline)
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate(path, expected, expected_size):
    if not path.is_file():
        raise ValueError(f"Asset is not a regular file: {path}")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(f"Size mismatch for {path}; preserve and inspect this file.")
    if expected is not None and sha256_file(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}; preserve and inspect this file.")


def _transport_allowed(url, allow_local_http):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and not parsed.username and not parsed.password:
        return True
    return (
        allow_local_http
        and parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and not parsed.username
        and not parsed.password
    )


def ensure_assets(
    model_dir,
    filenames,
    base_url=None,
    *,
    offline=None,
    checksums=None,
    sizes=None,
    allow_local_http=False,
):
    """Validate cached assets or atomically download bytes with pinned SHA256.

    Unknown legacy assets may only be supplied locally, never downloaded without
    a verified checksum. HTTP is allowed only for explicit loopback test fixtures.
    Trusted pickle provenance remains necessary after integrity verification.
    """
    offline = offline_mode(offline)
    checksums = asset_checksums() if checksums is None else checksums
    sizes = (
        {
            k: v["size_bytes"]
            for k, v in _metadata("model_release.json")["assets"].items()
        }
        if sizes is None
        else sizes
    )
    directory = Path(model_dir).expanduser()
    paths = {}
    for name in filenames:
        if (
            not name
            or Path(name).name != name
            or "\\" in name
            or ":" in name
            or name in {".", ".."}
        ):
            raise ValueError(f"Asset filename must be a basename: {name}")
        expected = checksums.get(name)
        if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid pinned SHA256 for {name}")
        expected_size = sizes.get(name)
        path = directory / name
        if path.exists():
            _validate(path, expected, expected_size)
        else:
            if offline:
                raise FileNotFoundError(f"Offline model asset missing: {path}")
            if expected is None:
                raise FileNotFoundError(
                    f"Legacy resource {name} has no verified release hash. Supply a trusted local file at {path}."
                )
            url = (
                (base_url or release_base_url()).rstrip("/")
                + "/"
                + urllib.parse.quote(name)
            )
            if not _transport_allowed(url, allow_local_http):
                raise ValueError(
                    "Model downloads require HTTPS; only explicit loopback HTTP fixtures are permitted."
                )
            directory.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    if not _transport_allowed(response.geturl(), allow_local_http):
                        raise ValueError(
                            "Model download redirected to an untrusted transport."
                        )
                    with tempfile.NamedTemporaryFile(
                        dir=directory, prefix=".asset-", delete=False
                    ) as f:
                        temporary = Path(f.name)
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            f.write(block)
                _validate(temporary, expected, expected_size)
                os.replace(temporary, path)
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Cannot obtain {name} from fixed release URL {url}: {exc}. The candidate Release may not be published yet; supply verified local assets or retry after publication."
                ) from exc
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if expected is None:
            warnings.warn(
                f"No verified release SHA256 for legacy asset {name}; use only trusted local files.",
                UserWarning,
                stacklevel=2,
            )
        paths[name] = path
    return paths


def download_release_models(model_dir=None, version=None, base_url=None, offline=None):
    """Fetch/check the four formal assets; no historical speed or low-data models."""
    from .constants._const import FENNOMIXMHC_MODEL_DIR

    return ensure_assets(
        model_dir or FENNOMIXMHC_MODEL_DIR,
        list(asset_checksums()),
        release_base_url(version, base_url),
        offline=offline,
    )


def ensure_esm2_cache(offline=None):
    """Keep upstream ESM2 separate; pin tested cache bytes, not our Release."""
    import torch

    checksums = _metadata("esm_asset_checksums.json")
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    for name in checksums:
        category = "regression" if "contact-regression" in name else "models"
        ensure_assets(
            cache,
            [name],
            f"https://dl.fbaipublicfiles.com/fair-esm/{category}",
            offline=offline,
            checksums=checksums,
            sizes={},
        )
