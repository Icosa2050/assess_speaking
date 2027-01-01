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
                time.sleep(.01)

    monkeypatch.setenv("WHISPER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_TOKEN", "never-send")
    def loopback(request):
        assert request.url.host == "127.0.0.1"
    monkeypatch.setattr("app_backend.whisper_transfer._https_only", loopback)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.digest, server.mode, server.ranges, server.requests = SHA, "", [], []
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


def test_stuck_reads_end_after_three_attempts(monkeypatch):
    calls = []
    def timeout(request):
        calls.append(request)
        raise httpx.ReadTimeout("stalled")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(timeout)) as client, pytest.raises(httpx.ReadTimeout):
        _stream(client, "https://example.org/model", BytesIO(), len(WEIGHTS), lambda *_: None)
    assert len(calls) == 3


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
        if stage == "link" and path.name == "model.bin":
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
@pytest.mark.parametrize("replaced", [True, False])
def test_cleanup_only_owned_interrupted_download(tmp_path, hub, replaced):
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
    if replaced:
        partial.rename(partial.with_suffix(".elsewhere"))
        partial.write_bytes(b"other owner")
    transfer(tmp_path, hub.url).recover()
    assert partial.exists() == replaced
    assert unrelated.read_bytes() == b"keep"
