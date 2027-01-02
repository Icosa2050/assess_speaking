"""One explicit local-model download, independent of global Hub/Xet settings."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import WeakFileLock
import httpx

from app_core.cloud_policy import atomic_json
from assessment_runtime.asr import (
    MODEL_DOWNLOAD_BYTES, _check_download_disk_space, _model_repo_id, _snapshot_ready,
)

_PROGRESS_RESET = 8 * 1024 * 1024
_MAX_ATTEMPTS = 32
_WAITS = (1, 3, 10, 30, 60)
_SMALL = {"config.json", "tokenizer.json", "vocabulary.txt", "vocabulary.json", "preprocessor_config.json"}


class ModelIntegrityError(ValueError):
    """No trustworthy digest or downloaded bytes do not match the pinned revision."""


def _https_only(request):
    if request.url.scheme != "https":
        raise ValueError("An HTTPS download address is required")
    request.headers.pop("authorization", None)


def _sha256(path, report, *, downloaded):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            report("verifying", downloaded)
            digest.update(chunk)
    report("verifying", downloaded)
    return digest.hexdigest()


def _stream(client, url, output, size, report):
    validator = None
    failures = checkpoint = 0
    for attempt in range(_MAX_ATTEMPTS):
        if attempt:
            if output.tell() >= checkpoint + _PROGRESS_RESET:
                checkpoint, failures = output.tell(), 0
            if failures == len(_WAITS):
                break
            for _ in range(10 * _WAITS[failures]):
                report("retrying", output.tell())
                time.sleep(.1)
            failures += 1
        offset = output.tell()
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if validator:
                headers["If-Range"] = validator
        try:
            with client.stream("GET", url, headers=headers) as response:
                status = response.status_code
                if status in {429, 500, 502, 503, 504} or (offset and status == 403):
                    if failures == len(_WAITS) or attempt + 1 == _MAX_ATTEMPTS:
                        response.raise_for_status()
                    continue  # Resolve the original URL again, not a stale signed redirect.
                if offset and status == 416:
                    output.seek(0)
                    output.truncate()
                    validator = None
                    continue
                response.raise_for_status()
                etag = response.headers.get("etag")
                if response.status_code == 206:
                    if (response.headers.get("content-range") != f"bytes {offset}-{size-1}/{size}"
                            or (validator and validator != etag)):
                        output.seek(0)
                        output.truncate()
                        continue
                elif offset:  # Server ignored Range or the validator changed.
                    output.seek(0)
                    output.truncate()
                validator = etag
                for chunk in response.iter_bytes():
                    if output.tell() + len(chunk) > size:
                        raise ModelIntegrityError("Unexpected model size")
                    output.write(chunk)
                    report("downloading", output.tell())
                if output.tell() == size:
                    return
        except httpx.TransportError:
            if attempt + 1 == _MAX_ATTEMPTS or (failures == len(_WAITS) and output.tell() < checkpoint + _PROGRESS_RESET):
                raise
    raise ModelIntegrityError("Incomplete transcription model")


class WhisperTransfer:
    def __init__(self, data: Path, cache: Path, *, api=None):
        self.receipt = data / "whisper-transfer" / "partial.json"
        self.cache = cache.resolve()
        self.api = api or HfApi(endpoint="https://huggingface.co", token=False)

    def recover(self):
        if self.receipt.is_file():
            try:
                with WeakFileLock(self.receipt.with_suffix(".lock"), timeout=.1):
                    self._cleanup()
            except (TimeoutError, OSError):
                pass  # A live writer owns the receipt, or disk access must wait.

    def _cleanup(self):
        if not self.receipt.is_file():
            return
        try:
            record = json.loads(self.receipt.read_text(encoding="utf-8"))
            path = self.cache / record["path"]
            if (path.parent.name == "blobs" and path.parent.parent.parent == self.cache
                    and path.parent.resolve() == path.parent
                    and re.fullmatch(r"vostavo-[0-9a-f]{32}\.incomplete", path.name)):
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_ino == record["ino"]:
                    path.unlink()
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            pass  # A missing or unrecognised file is never ours to delete.
        self.receipt.unlink(missing_ok=True)

    def _model_folder(self, repo):
        return self.cache / repo_folder_name(repo_id=repo, repo_type="model")

    def needs_repair(self, model_size):
        # A plain Hub download would reuse the damaged blob already in the cache.
        snapshots = self._model_folder(_model_repo_id(model_size)) / "snapshots"
        return any(snapshots.glob("*/.vostavo-unusable"))

    def download(self, model_size, *, progress_callback):
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        with WeakFileLock(self.receipt.with_suffix(".lock"), timeout=1):
            self._cleanup()
            progress_callback({"stage": "checking_cache"})
            repo = _model_repo_id(model_size)
            folder = self._model_folder(repo)
            if any(_snapshot_ready(p) for p in (folder / "snapshots").glob("*")):
                return
            _check_download_disk_space(MODEL_DOWNLOAD_BYTES)
            try:
                info = self.api.model_info(repo, files_metadata=True, token=False, timeout=15)
            except (TypeError, KeyError) as exc:
                raise ModelIntegrityError("Missing transcription model metadata") from exc
            item = next((f for f in info.siblings if f.rfilename == "model.bin"), None)
            digest = item.lfs.sha256 if item and item.lfs else None
            if (not re.fullmatch("[0-9a-f]{40}", info.sha or "") or not item or not item.size
                    or not re.fullmatch("[0-9a-f]{64}", digest or "")):
                raise ModelIntegrityError("Missing transcription model metadata")
            required = item.size + sum(f.size or 0 for f in info.siblings if f.rfilename in _SMALL)
            _check_download_disk_space(max(required, MODEL_DOWNLOAD_BYTES))
            snapshot = folder / "snapshots" / info.sha
            lock = self.cache / ".locks" / folder.name / (digest + ".lock")
            for directory in (snapshot, folder / "blobs", folder / "refs", lock.parent):
                if directory.resolve() != directory:
                    raise ValueError("Invalid model location")
                directory.mkdir(parents=True, exist_ok=True)
            invalid = snapshot / ".vostavo-unusable"
            repair = invalid.exists()
            for sibling in info.siblings:
                if sibling.rfilename in _SMALL:
                    progress_callback({"stage": "starting_download"})
                    hf_hub_download(repo, sibling.rfilename, revision=info.sha, token=False,
                                    endpoint=self.api.endpoint, cache_dir=self.cache, etag_timeout=10, force_download=repair)

            def report(stage, count):
                progress_callback(dict(stage=stage, downloaded_bytes=count, total_bytes=item.size))

            blob = folder / "blobs" / digest
            link = snapshot / "model.bin"
            with WeakFileLock(lock, timeout=5):
                if (repair or blob.is_symlink() or not blob.is_file() or blob.stat().st_size != item.size
                        or _sha256(blob, report, downloaded=0) != digest):
                    url = hf_hub_url(repo, "model.bin", revision=info.sha, endpoint=self.api.endpoint)
                    self._fetch(url, blob, item.size, report)
                if blob.is_symlink() or blob.stat().st_size != item.size:
                    raise ModelIntegrityError("Invalid cached model")
                atomic_json(snapshot / ".vostavo-weights.json", dict(blob=digest, size=item.size))
                temporary = snapshot / f".model.bin.{uuid4().hex}"
                try:
                    temporary.symlink_to(os.path.relpath(blob, snapshot))
                    temporary.replace(link)
                finally:
                    temporary.unlink(missing_ok=True)
                if repair:
                    invalid.unlink(missing_ok=True)
                if link.resolve() != blob or not _snapshot_ready(snapshot):
                    raise ModelIntegrityError("Incomplete transcription model")
                ref = folder / "refs" / "main"
                tmp = ref.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    tmp.write_text(info.sha, encoding="ascii")
                    tmp.replace(ref)
                finally:
                    tmp.unlink(missing_ok=True)

    def _fetch(self, url, blob, size, report):
        # Hub 1.33 has no per-request Xet switch. Stream only the weights over
        # HTTP, with environment proxies and a policy applied to every redirect.
        path = blob.with_name(f"vostavo-{uuid4().hex}.incomplete")
        hooks = {"request": [_https_only]}
        try:
            with path.open("xb") as output:
                info = os.fstat(output.fileno())
                try:
                    atomic_json(self.receipt, dict(path=str(path.relative_to(self.cache)), ino=info.st_ino))
                except OSError:
                    path.unlink(missing_ok=True)  # Still our exclusive, empty file.
                    raise
                report("downloading", 0)
                with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(20, connect=10), event_hooks=hooks) as client:
                    _stream(client, url, output, size, report)
                output.flush()
                os.fsync(output.fileno())
            if path.stat().st_size != size or _sha256(path, report, downloaded=size) != blob.name:
                raise ModelIntegrityError("Model integrity check failed")
            path.replace(blob)
        finally:
            self._cleanup()
