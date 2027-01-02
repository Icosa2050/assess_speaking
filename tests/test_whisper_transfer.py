"""Real Hub cache layout, synthetic weights and a loopback-only origin."""
import hashlib
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import WeakFileLock
import httpx
import pytest

from app_backend.whisper_transfer import ModelIntegrityError, WhisperTransfer, _https_only, _stream
from assessment_runtime.asr import _model_repo_id, _snapshot_ready

MODEL = "large-v3-turbo"
REPO = _model_repo_id(MODEL)
REV = "a"*40
BLOCK = b"w" * 65536
WEIGHTS = BLOCK*16
SHA = hashlib.sha256(WEIGHTS).hexdigest()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", "1")
            self.send_header("X-Repo-Commit", REV)
            self.send_header("ETag", '"small"')
            self.end_headers()

        def do_GET(self):
            state = self.server
            state.requests.append((self.path, self.headers.get("Authorization")))
            if self.path.startswith("/api/models/"):
                entries = [dict(rfilename=name, size=1) for name in ("config.json", "tokenizer.json", "vocabulary.txt")]
                entries.append(dict(rfilename="model.bin", size=len(WEIGHTS),
                    lfs=dict(sha256=state.digest, size=len(WEIGHTS), pointerSize=1)))
                data = json.dumps(dict(id=REPO, sha=REV, siblings=entries)).encode()
            else:
                data = WEIGHTS if self.path.endswith("model.bin") else b"x"
            partial = False
            if data is WEIGHTS:
                state.ranges.append(self.headers.get("Range"))
                partial = len(state.ranges) == 2 and state.mode in ("resume", "changed")
                if partial:
                    data = data[len(BLOCK):]
            self.send_response(206 if partial else 200)
            if partial:
                self.send_header("Content-Range", f"bytes {len(BLOCK)}-{len(WEIGHTS)-1}/{len(WEIGHTS)}")
            self.send_header("ETag", '"new"' if partial and state.mode == "changed" else '"start"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data is WEIGHTS and state.mode and len(state.ranges) == 1:
                data = BLOCK  # close early after a single chunk
            for offset in range(0, len(data), len(BLOCK)):
                try:
                    self.wfile.write(data[offset:offset+len(BLOCK)])
                except ConnectionError:
                    break
                if data is WEIGHTS and offset == 0:
                    state.release.wait(3)
                time.sleep(.01)

    monkeypatch.setenv("WHISPER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_TOKEN", "never-send")
    def loopback(request):
        assert request.url.host == "127.0.0.1"
    monkeypatch.setattr("app_backend.whisper_transfer._https_only", loopback)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.digest, server.mode, server.ranges, server.requests = SHA, "", [], []
        server.release = threading.Event()
        server.release.set()
        server.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(2)


def transfer(root, url):
    return WhisperTransfer(root / "data", root / "cache", api=HfApi(endpoint=url, token=False))


@pytest.mark.parametrize("mode", ["resume", "ignored", "changed"])
def test_range_recovery_and_anonymous_hub_cache(tmp_path, hub, mode):
    hub.mode = mode
    task = transfer(tmp_path, hub.url)
    progress = []
    def on_progress(event):
        if not progress and event.get("downloaded_bytes"):
            lock, = task.cache.rglob(SHA + ".lock")
            with pytest.raises(TimeoutError), WeakFileLock(lock, timeout=.03):
                pytest.fail("Hub blob lock was not held")
            # An unrelated Hub caller can still use the ordinary pinned path.
            config = hf_hub_download(REPO, "config.json", revision=REV, endpoint=hub.url,
                                     cache_dir=task.cache, token=False)
            assert Path(config).read_bytes() == b"x"
            progress.append(event)
    task.download(MODEL, progress_callback=on_progress)
    assert progress
    assert hub.ranges == [None, f"bytes={len(BLOCK)}-"] + ([None] if mode == "changed" else [])
    assert all(not auth for _, auth in hub.requests)
    assert all(REV in path for path, _ in hub.requests if not path.startswith("/api/"))
    options = dict(cache_dir=task.cache, token=False, local_files_only=True)
    assert Path(hf_hub_download(REPO, "model.bin", **options)).read_bytes() == WEIGHTS
    assert _snapshot_ready(Path(snapshot_download(REPO, **options)))
    assert not list(tmp_path.rglob("*.incomplete"))
    hub.requests.clear()
    task.download(MODEL, progress_callback=lambda event: None)
    assert not hub.requests


@pytest.mark.parametrize("case", ["valid", "corrupt", "cancel"])
def test_verify_reused_weights_before_publication(tmp_path, hub, case):
    from app_backend.whisper_downloads import WhisperDownloadManager

    task = transfer(tmp_path, hub.url)
    folder = task.cache / ("models--" + REPO.replace("/", "--"))
    blob = folder / "blobs" / SHA
    blob.parent.mkdir(parents=True)
    blob.write_bytes(bytes(len(WEIGHTS)) if case == "corrupt" else WEIGHTS)
    snapshot = folder / "snapshots" / REV

    def download(model, *, progress_callback):
        def progress(event):
            if case == "cancel" and event["stage"] == "verifying":
                manager.cancel(model)
            progress_callback(event)
        task.download(model, progress_callback=progress)

    manager = WhisperDownloadManager(download)
    manager.start(MODEL)
    assert manager.wait(MODEL, 5)
    assert hub.ranges == ([None] if case == "corrupt" else [])
    assert blob.read_bytes() == WEIGHTS
    if case == "cancel":
        assert manager.status(MODEL).status == "cancelled"
        assert not (snapshot / ".vostavo-weights.json").exists()
        assert not (snapshot / "model.bin").is_symlink()
        assert not (folder / "refs" / "main").exists()
    else:
        assert manager.status(MODEL).status == "completed"
        assert _snapshot_ready(snapshot)
        assert (snapshot / "model.bin").resolve() == blob


@pytest.mark.parametrize("failure", ["digest", "missing", "verify", "retry"])
def test_failed_or_cancelled_transfer_never_publishes(tmp_path, hub, failure):
    task = transfer(tmp_path, hub.url)
    hub.digest = {"digest": "0"*64, "missing": ""}.get(failure, SHA)
    hub.mode = "resume" if failure == "retry" else ""
    def stop(event):
        if event["stage"] == {"verify": "verifying", "retry": "retrying"}.get(failure):
            raise InterruptedError
    with pytest.raises(InterruptedError if failure in ("verify", "retry") else ModelIntegrityError):
        task.download(MODEL, progress_callback=stop)
    assert not list(tmp_path.rglob("*.incomplete"))
    assert not list(tmp_path.rglob("model.bin"))
    assert not list(tmp_path.rglob(SHA))


def test_stuck_reads_end_after_five_retries(monkeypatch):
    calls = []
    def timeout(request):
        calls.append(request)
        raise httpx.ReadTimeout("stalled")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(timeout)) as client, pytest.raises(httpx.ReadTimeout):
        _stream(client, "https://example.org/model", BytesIO(), len(WEIGHTS), lambda *_: None)
    assert len(calls) == 6


def test_redirect_policy():
    with pytest.raises(ValueError):
        _https_only(httpx.Request("GET", "http://example.org/model"))
    destination = httpx.Request("GET", "https://cdn.example.org/model", headers={"Authorization": "never-send"})
    _https_only(destination)
    assert "authorization" not in destination.headers


@pytest.mark.parametrize("stage", ["blob", "link", "ref"])
def test_interrupted_publication_never_looks_half_ready(tmp_path, hub, monkeypatch, stage):
    task = transfer(tmp_path, hub.url)
    replace, link = Path.replace, Path.symlink_to
    def publishing(path, target):
        if target.name == (SHA if stage == "blob" else "main" if stage == "ref" else ""):
            raise OSError("interrupted")
        return replace(path, target)
    def linking(path, dest, *args, **kwargs):
        if stage == "link" and path.name.startswith(".model.bin."):
            raise OSError("interrupted")
        return link(path, dest, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(Path, "replace", publishing)
        m.setattr(Path, "symlink_to", linking)
        with pytest.raises(OSError, match="interrupted"):
            task.download(MODEL, progress_callback=lambda event: None)
    snapshot, = task.cache.rglob(REV)
    assert _snapshot_ready(snapshot) == (stage == "ref")
    assert not list(tmp_path.rglob("*.incomplete"))
    if stage == "ref":
        assert (snapshot / "model.bin").read_bytes() == WEIGHTS


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL")
@pytest.mark.parametrize("case", ["original", "reboot", "replaced"])
def test_cleanup_only_owned_interrupted_download(tmp_path, hub, case):
    script = """
import os, signal, sys
from pathlib import Path
from huggingface_hub import HfApi
from app_backend.whisper_transfer import WhisperTransfer
import app_backend.whisper_transfer as module
def loopback(request):
    assert request.url.host == "127.0.0.1"
module._https_only = loopback
root = Path(sys.argv[1])
def progress(event):
    if event.get("downloaded_bytes", 0) > 65536:
        os.kill(os.getpid(), signal.SIGKILL)
WhisperTransfer(root / "data", root / "cache", api=HfApi(endpoint=sys.argv[2], token=False)).download(
    "large-v3-turbo", progress_callback=progress)
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), hub.url], timeout=15)
    assert result.returncode == -signal.SIGKILL
    partial, = tmp_path.rglob("*.incomplete")
    assert partial.stat().st_size > 0
    unrelated = partial.with_name("another.incomplete")
    unrelated.write_bytes(b"keep")
    downloader = transfer(tmp_path, hub.url)
    if case == "reboot":
        record = json.loads(downloader.receipt.read_text())
        record["dev"] = partial.stat().st_dev + 1  # Older receipt, device renumbered at boot.
        downloader.receipt.write_text(json.dumps(record))
    elif case == "replaced":
        partial.rename(partial.with_suffix(".elsewhere"))
        partial.write_bytes(b"other owner")
    downloader.recover()
    assert partial.exists() == (case == "replaced")
    assert unrelated.read_bytes() == b"keep"


@pytest.mark.parametrize("status", [403, 416, 429, 500, 502, 503, 504, 404])
def test_retry_response_after_interruption(status, monkeypatch):
    seen = []
    def request(req):
        seen.append(req.headers.get("Range"))
        if len(seen) == 1:
            return httpx.Response(200, content=b"one")
        if len(seen) == 2:
            return httpx.Response(status)
        if status == 416:
            return httpx.Response(200, content=b"onetwo")
        return httpx.Response(206, headers={"Content-Range": "bytes 3-5/6"}, content=b"two")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        output = BytesIO()
        if status == 404:
            with pytest.raises(httpx.HTTPStatusError):
                _stream(client, "https://example.org/model", output, 6, lambda *_: None)
            assert len(seen) == 2
        else:
            _stream(client, "https://example.org/model", output, 6, lambda *_: None)
            assert output.getvalue() == b"onetwo"
            assert seen == [None, "bytes=3-", None if status == 416 else "bytes=3-"]


def test_repeated_progress_resets_retries_but_not_overall_limit(monkeypatch):
    from app_backend import whisper_transfer as module
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(module, "_PROGRESS_RESET", 8)
    calls = []
    def advance(req):
        offset = len(calls)*8
        calls.append(offset)
        return httpx.Response(206, headers={"Content-Range": f"bytes {offset}-9999/10000"}, content=b"moremore")
    with httpx.Client(transport=httpx.MockTransport(advance)) as client, pytest.raises(ModelIntegrityError):
        _stream(client, "https://example.org/model", BytesIO(), 10000, lambda *_: None)
    assert len(calls) == module._MAX_ATTEMPTS > 4


@pytest.mark.parametrize("damage", ["truncated", "dangling", "elsewhere"])
def test_retry_repairs_blob_and_link_without_writing_through_them(tmp_path, hub, damage):
    task = transfer(tmp_path, hub.url)
    task.download(MODEL, progress_callback=lambda event: None)
    link, = task.cache.rglob("model.bin")
    outside = tmp_path / "outside"
    if damage == "truncated":
        link.write_bytes(b"short")
    else:
        if damage == "elsewhere":
            outside.write_bytes(WEIGHTS)
        link.unlink()
        link.symlink_to(outside)
    if damage == "elsewhere":
        (link.parent / ".vostavo-weights.json").unlink()  # older Hub snapshot
    assert not _snapshot_ready(link.parent)
    task.download(MODEL, progress_callback=lambda event: None)
    assert link.resolve().name == SHA and link.read_bytes() == WEIGHTS
    assert _snapshot_ready(link.parent)
    assert outside.exists() == (damage == "elsewhere")


def test_cancel_in_file(tmp_path, hub):
    from app_backend.whisper_downloads import WhisperDownloadManager
    from huggingface_hub import constants
    original = constants.HF_HUB_DISABLE_XET
    task = transfer(tmp_path, hub.url)
    manager = WhisperDownloadManager(task.download)
    hub.release.clear()
    manager.start(MODEL)
    try:
        deadline = time.monotonic() + 5
        while not manager.status(MODEL).downloaded_bytes and time.monotonic() < deadline:
            time.sleep(.005)
        assert 0 < manager.status(MODEL).progress < 1
        assert constants.HF_HUB_DISABLE_XET == original
        assert manager.cancel(MODEL).stage == "stopping"
    finally:
        hub.release.set()
    assert manager.wait(MODEL, 3)
    assert manager.status(MODEL).status == "cancelled"
    assert not list(tmp_path.rglob("*.incomplete"))
    assert not list(tmp_path.rglob("model.bin"))
    manager.start(MODEL)
    assert manager.wait(MODEL, 5)
    assert manager.status(MODEL).progress == 1
    assert next(tmp_path.rglob("model.bin")).read_bytes() == BLOCK*16


def test_full_disk_during_transfer(tmp_path, hub, monkeypatch):
    import errno
    from app_backend.whisper_downloads import WhisperDownloadManager
    task = transfer(tmp_path, hub.url)
    manager = WhisperDownloadManager(task.download)
    def fill_disk(client, url, output, size, report):
        output.write(BLOCK)
        raise OSError(errno.ENOSPC, "full")
    with monkeypatch.context() as m:
        m.setattr("app_backend.whisper_transfer._stream", fill_disk)
        manager.start(MODEL)
        assert manager.wait(MODEL, 5)
    assert manager.status(MODEL).error.code == "storage_error"
    assert not task.receipt.exists() and not list(tmp_path.rglob("*.incomplete"))
    manager.start(MODEL)
    assert manager.wait(MODEL, 5)
    assert manager.status(MODEL).status == "completed"


def test_space_checked_before_contacting_hub(tmp_path, hub, monkeypatch):
    from assessment_runtime import asr
    from types import SimpleNamespace
    monkeypatch.setattr(asr.shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    with pytest.raises(asr.InsufficientDiskSpaceError):
        transfer(tmp_path, hub.url).download(MODEL, progress_callback=lambda event: None)
    assert not hub.requests
    space = asr.model_download_disk_space()
    assert space["required_bytes"] - space["available_bytes"] == asr.MODEL_DOWNLOAD_BYTES + asr.MODEL_DOWNLOAD_RESERVE_BYTES - 100


@patch.dict(os.environ)
def test_snapshot_and_status_with_symlinked_cache_root(tmp_path, monkeypatch):
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from fastapi.testclient import TestClient
    from assessment_runtime import asr
    os.environ["WHISPER_CACHE_DIR"] = str(tmp_path / "cache" / "whisper")
    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8774)
    link = tmp_path / "moved"
    link.symlink_to(config.app_data.whisper_cache_dir, target_is_directory=True)
    monkeypatch.setattr(asr, "_whisper_cache_root", lambda: link)
    folder = link / ("models--" + REPO.replace("/", "--"))
    snapshot = folder / "snapshots" / REV
    snapshot.mkdir(parents=True)
    (folder / "blobs").mkdir()
    (folder / "blobs" / SHA).write_bytes(WEIGHTS)
    (snapshot / "model.bin").symlink_to("../../blobs/" + SHA)
    for name in ("config.json", "tokenizer.json", "vocabulary.txt"):
        (snapshot / name).touch()
    (snapshot / ".vostavo-weights.json").write_text(json.dumps(dict(blob=SHA, size=len(WEIGHTS))))
    response = TestClient(create_app(config)).get(f"/v1/runtime/whisper-models/{MODEL}")
    assert (_snapshot_ready(snapshot), response.json()["cached"]) == (True, True)


@pytest.mark.parametrize("status", [429, 503])
def test_exhausted_server_retries_are_not_integrity_failures(status, monkeypatch):
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(status))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            _stream(client, "https://example.org/model", BytesIO(), 10, lambda *_: None)
    assert sum(waits) == pytest.approx(104)


def test_cancel_during_longest_retry(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _: None)
    ticks = []
    def cancel(stage, count):
        ticks.append(stage)
        if len(ticks) == 450:  # one second into the 60-second retry
            raise InterruptedError
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as client:
        with pytest.raises(InterruptedError):
            _stream(client, "https://example.org/model", BytesIO(), 10, cancel)


@patch.dict(os.environ)
def test_plain_download_repairs_only_a_marked_model(tmp_path, hub, monkeypatch):
    from app_backend.app import create_app
    from app_backend.config import build_backend_runtime_config
    from fastapi.testclient import TestClient
    from assessment_runtime import asr

    config = build_backend_runtime_config(app_data_dir=tmp_path / "app", cache_dir=tmp_path / "cache", port=8774)
    task = WhisperTransfer(config.app_data.root, config.app_data.whisper_cache_dir, api=HfApi(endpoint=hub.url, token=False))
    monkeypatch.setattr(asr, "_whisper_cache_root", lambda: task.cache)
    with patch("app_backend.app.WhisperTransfer", return_value=task):
        app = create_app(config)
    client = TestClient(app)
    url = f"/v1/runtime/whisper-models/{MODEL}"

    # A marker for another model must not change the ordinary download path.
    other = task.cache / "models--other" / "snapshots" / REV
    other.mkdir(parents=True)
    (other / ".vostavo-unusable").touch()
    with patch("app_backend.app.download_whisper_model") as plain:
        assert client.post(url + "/download").status_code == 202
        assert app.state.whisper_downloads.wait(MODEL, 5)
        plain.assert_called_once()

    task.download(MODEL, progress_callback=lambda _: None)
    snapshot = Path(asr._resolve_cached_model_path(MODEL))
    weights = snapshot / 'model.bin'
    weights.write_bytes(bytes(len(WEIGHTS)))
    assert asr.mark_unusable_snapshot(MODEL)
    assert not _snapshot_ready(snapshot)
    with patch("app_backend.app.download_whisper_model") as plain:
        assert client.post(url + "/download").status_code == 202
        assert app.state.whisper_downloads.wait(MODEL, 5)
        plain.assert_not_called()
    assert not (snapshot / ".vostavo-unusable").exists()
    assert _snapshot_ready(snapshot) and weights.read_bytes() == WEIGHTS
    assert client.get(url).json()["cached"] is True
