"""Real loopback HTTP fixture; never contact or create a GitHub Release."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fennomix_mhc.model_assets import ensure_assets, release_base_url


@pytest.fixture
def asset_server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    state = {"payload": b"fixture model bytes", "requests": 0, "status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(state["payload"])))
            self.end_headers()
            self.wfile.write(state["payload"])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_fixed_release_selection(monkeypatch):
    monkeypatch.delenv("FENNOMIX_MHC_RELEASE_BASE_URL", raising=False)
    monkeypatch.delenv("FENNOMIX_MHC_MODEL_VERSION", raising=False)
    assert release_base_url().endswith("/releases/download/v0.1.0-rc1")
    monkeypatch.setenv("FENNOMIX_MHC_MODEL_VERSION", "v0.1.1-rc1")
    assert release_base_url().endswith("/v0.1.1-rc1")
    assert (
        release_base_url(base_url="https://mirror.invalid/models")
        == "https://mirror.invalid/models"
    )
    with pytest.raises(ValueError, match="fixed"):
        release_base_url("latest")
    with pytest.raises(ValueError, match="latest"):
        release_base_url(base_url="https://github.com/a/b/releases/latest/download")


def test_http_fixture_download_and_cache(tmp_path, asset_server):
    url, state = asset_server
    expected = hashlib.sha256(state["payload"]).hexdigest()
    kwargs = {
        "checksums": {"test.bin": expected},
        "sizes": {"test.bin": len(state["payload"])},
        "allow_local_http": True,
        "offline": False,
    }
    paths = ensure_assets(tmp_path, ["test.bin"], url, **kwargs)
    assert paths["test.bin"].read_bytes() == state["payload"]
    assert state["requests"] == 1
    ensure_assets(tmp_path, ["test.bin"], url, **kwargs)
    assert state["requests"] == 1
    assert not list(tmp_path.glob(".asset-*"))
    paths["test.bin"].write_bytes(b"damaged cached file")
    with pytest.raises(ValueError, match="mismatch"):
        ensure_assets(tmp_path, ["test.bin"], url, **kwargs)
    assert state["requests"] == 1


def test_download_hash_failure_leaves_no_complete_file(tmp_path, asset_server):
    url, state = asset_server
    with pytest.raises(ValueError, match="SHA256"):
        ensure_assets(
            tmp_path,
            ["bad.bin"],
            url,
            checksums={"bad.bin": "0" * 64},
            sizes={},
            allow_local_http=True,
            offline=False,
        )
    assert not (tmp_path / "bad.bin").exists()
    assert not list(tmp_path.glob(".asset-*"))


def test_http_failure_is_actionable_and_no_partial_file(tmp_path, asset_server):
    url, state = asset_server
    state["status"] = 404
    with pytest.raises(RuntimeError, match="may not be published"):
        ensure_assets(
            tmp_path,
            ["missing.bin"],
            url,
            checksums={"missing.bin": "0" * 64},
            sizes={},
            allow_local_http=True,
            offline=False,
        )
    assert not (tmp_path / "missing.bin").exists()
    assert not list(tmp_path.glob(".asset-*"))


def test_managed_checkpoint_rejected_before_deserialization(tmp_path, monkeypatch):
    from fennomix_mhc import binding_classifier as classifier

    monkeypatch.setattr(classifier, "FENNOMIXMHC_MODEL_DIR", str(tmp_path))
    p = tmp_path / "binding_classifier.pt"
    p.write_bytes(b"damaged checkpoint")

    def forbidden(*a, **kw):
        raise AssertionError("Must not deserialize a mismatched managed asset")

    monkeypatch.setattr(classifier.torch, "load", forbidden)
    with pytest.raises(ValueError, match="mismatch"):
        classifier._load_binding_classifier_checkpoint(p, device="cpu")


def test_esm_offline_cannot_fall_through_to_upstream(tmp_path, monkeypatch):
    from fennomix_mhc.model_assets import ensure_esm2_cache

    monkeypatch.setattr("torch.hub.get_dir", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Offline"):
        ensure_esm2_cache(offline=True)


def test_no_unverified_legacy_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="no verified release hash"):
        ensure_assets(tmp_path, ["legacy.fasta"], "https://invalid.test", offline=False)
