"""Explicit local cache and atomic downloads; no model or scoring changes."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request
import warnings


def asset_checksums():
    with (Path(__file__).parent / "constants" / "asset_checksums.json").open() as f:
        return json.load(f)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_assets(model_dir, filenames, base_url, *, offline=None, checksums=None):
    """Resolve selected assets; never overwrite an existing mismatched file.

    Original encoder/library checksums are pinned. Legacy pseudo/background assets
    without verified hashes remain explicitly unverified for compatibility. Pickle
    libraries must come from a trusted source; a hash is not a serialization sandbox.
    """
    offline = (os.environ.get("FENNOMIX_MHC_OFFLINE", "0").lower() in {"1", "true", "yes"}
               if offline is None else offline)
    checksums = asset_checksums() if checksums is None else checksums
    directory = Path(model_dir).expanduser()
    paths = {}
    for name in filenames:
        if Path(name).name != name or "\\" in name:
            raise ValueError(f"Asset filename must be a basename: {name}")
        expected = checksums.get(name)
        path = directory / name
        if path.exists():
            if not path.is_file():
                raise ValueError(f"Asset is not a regular file: {path}")
            if expected and sha256_file(path) != expected:
                raise ValueError(f"SHA256 mismatch for {path}; preserve and inspect this file.")
        else:
            if offline:
                raise FileNotFoundError(f"Offline model asset missing: {path}")
            url = base_url.rstrip("/") + "/" + urllib.parse.quote(name)
            if urllib.parse.urlparse(url).scheme != "https":
                raise ValueError("Model downloads require HTTPS with certificate verification.")
            directory.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    if urllib.parse.urlparse(response.geturl()).scheme != "https":
                        raise ValueError("Model download redirected away from HTTPS.")
                    with tempfile.NamedTemporaryFile(dir=directory, prefix=".asset-", delete=False) as f:
                        temporary = Path(f.name)
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            f.write(block)
                if expected and sha256_file(temporary) != expected:
                    raise ValueError(f"SHA256 mismatch for downloaded {name}")
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if expected is None:
            warnings.warn(f"No verified release SHA256 for legacy asset {name}; use only trusted files.",
                          UserWarning, stacklevel=2)
        paths[name] = path
    return paths
