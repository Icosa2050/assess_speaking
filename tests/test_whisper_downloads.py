import tempfile
import threading
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import JobStatus
from app_backend.whisper_downloads import WhisperDownloadManager
from assessment_runtime.asr import InsufficientDiskSpaceError


class _BlockingDownload:
    """Fake download that reports progress, then waits until the test releases it."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.progress_reported = threading.Event()
        self.release = threading.Event()
        self._error = error

    def __call__(self, model_size, *, progress_callback):
        self.calls.append(model_size)
        progress_callback({"stage": "starting_download", "model": model_size, "total_bytes": 400, "downloaded_bytes": 0})
        progress_callback(
            {
                "stage": "downloading",
                "model": model_size,
                "total_bytes": 400,
                "downloaded_bytes": 100,
                "completed_files": 1,
                "total_files": 4,
            }
        )
        self.progress_reported.set()
        if not self.release.wait(5):
            raise AssertionError("test never released the fake download")
        if self._error is not None:
            raise self._error
        return {"model": model_size, "cached": True}


class WhisperDownloadManagerTests(unittest.TestCase):
    def test_reports_progress_and_completes(self):
        download = _BlockingDownload()
        manager = WhisperDownloadManager(download)

        started = manager.start("large-v3-turbo")
        self.assertIn(started.status, {JobStatus.QUEUED, JobStatus.RUNNING})
        self.assertTrue(download.progress_reported.wait(5))

        running = manager.status("large-v3-turbo")
        self.assertEqual(running.status, JobStatus.RUNNING)
        self.assertEqual(running.stage, "downloading")
        self.assertEqual((running.downloaded_bytes, running.total_bytes), (100, 400))
        self.assertEqual((running.completed_files, running.total_files), (1, 4))
        self.assertAlmostEqual(running.progress, 0.25)

        download.release.set()
        self.assertTrue(manager.wait("large-v3-turbo", timeout=5))
        finished = manager.status("large-v3-turbo")
        self.assertEqual(finished.status, JobStatus.COMPLETED)
        self.assertEqual(finished.progress, 1.0)
        self.assertIsNone(finished.error)

    def test_concurrent_starts_share_one_download(self):
        download = _BlockingDownload()
        manager = WhisperDownloadManager(download)

        first = manager.start("large-v3-turbo")
        self.assertTrue(download.progress_reported.wait(5))
        second = manager.start("large-v3-turbo")

        self.assertEqual(first.started_at, second.started_at)
        self.assertEqual(download.calls, ["large-v3-turbo"])
        download.release.set()
        self.assertTrue(manager.wait("large-v3-turbo", timeout=5))
        self.assertEqual(download.calls, ["large-v3-turbo"])

    def test_failure_is_reported_and_retry_starts_a_new_job(self):
        failing = _BlockingDownload(error=OSError("network unreachable"))
        manager = WhisperDownloadManager(failing)

        manager.start("large-v3-turbo")
        failing.release.set()
        self.assertTrue(manager.wait("large-v3-turbo", timeout=5))
        failed = manager.status("large-v3-turbo")
        self.assertEqual(failed.status, JobStatus.FAILED)
        self.assertEqual(failed.error.code.value, "runtime_error")
        self.assertEqual(failed.error.detail, "network unreachable")

        failing._error = None
        retried = manager.start("large-v3-turbo")
        self.assertIn(retried.status, {JobStatus.QUEUED, JobStatus.RUNNING})
        self.assertTrue(manager.wait("large-v3-turbo", timeout=5))
        self.assertEqual(manager.status("large-v3-turbo").status, JobStatus.COMPLETED)
        self.assertEqual(failing.calls, ["large-v3-turbo", "large-v3-turbo"])

    def test_status_is_none_before_any_download(self):
        manager = WhisperDownloadManager(_BlockingDownload())
        self.assertIsNone(manager.status("large-v3-turbo"))
        self.assertTrue(manager.wait("large-v3-turbo", timeout=0))

    def test_disk_preflight_failure_has_storage_error_code(self):
        failing = _BlockingDownload(error=InsufficientDiskSpaceError("not enough space"))
        manager = WhisperDownloadManager(failing)
        manager.start("large-v3-turbo")
        failing.release.set()
        self.assertTrue(manager.wait("large-v3-turbo", timeout=5))
        self.assertEqual(manager.status("large-v3-turbo").error.code.value, "storage_error")


class WhisperDownloadRouteTests(unittest.TestCase):
    def test_download_route_returns_immediately_and_status_route_reports_progress(self):
        download = _BlockingDownload()
        status_payload = {
            "model": "large-v3-turbo",
            "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            "cached": False,
            "cached_path": "",
            "recommended": False,
            "recommendation_reason": "",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, app_data_dir=tmpdir, cache_dir=tmpdir, port=8774)
            app = create_app(config)
            client = TestClient(app)
            with mock.patch("app_backend.app.download_whisper_model", side_effect=download), mock.patch(
                "app_backend.app.whisper_model_status", return_value=status_payload
            ):
                self.assertEqual(client.get("/v1/runtime/whisper-models/small").status_code, 400)
                self.assertEqual(client.post("/v1/runtime/whisper-models/small/download").status_code, 400)
                started = client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                self.assertEqual(started.status_code, 202)
                self.assertIn(started.json()["download"]["status"], {"queued", "running"})
                self.assertTrue(download.progress_reported.wait(5))

                again = client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                self.assertEqual(again.status_code, 202)
                self.assertEqual(again.json()["download"]["started_at"], started.json()["download"]["started_at"])

                polled = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()["download"]
                self.assertEqual(polled["status"], "running")
                self.assertEqual(polled["downloaded_bytes"], 100)
                self.assertEqual(polled["total_bytes"], 400)
                self.assertAlmostEqual(polled["progress"], 0.25)

                download.release.set()
                self.assertTrue(app.state.whisper_downloads.wait("large-v3-turbo", timeout=5))
                done = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()["download"]
            self.assertEqual(done["status"], "completed")
            self.assertEqual(download.calls, ["large-v3-turbo"])

    def test_completed_snapshot_is_ready_even_when_hub_worker_has_not_returned(self):
        download = _BlockingDownload()
        cached = False
        def model_status(_model):
            return {
                "model": "large-v3-turbo", "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                "cached": cached, "cached_path": "/Users/tester/Library/Caches/Vostavo/whisper/snapshot" if cached else "",
            }
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, app_data_dir=tmpdir, cache_dir=tmpdir, port=8774)
            app = create_app(config)
            client = TestClient(app)
            with mock.patch("app_backend.app.download_whisper_model", side_effect=download), mock.patch(
                "app_backend.app.whisper_model_status", side_effect=model_status
            ):
                try:
                    started = client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                    self.assertEqual(started.status_code, 202)
                    self.assertTrue(download.progress_reported.wait(5))
                    cached = True  # xet has installed the complete snapshot, but its call has not returned.
                    ready = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()
                    self.assertTrue(ready["cached"])
                    self.assertEqual(ready["download"]["status"], "completed")
                    self.assertEqual(ready["download"]["progress"], 1)
                    client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                    self.assertEqual(download.calls, ["large-v3-turbo"])
                finally:
                    download.release.set()
                    app.state.whisper_downloads.wait("large-v3-turbo", timeout=5)

    def test_failed_job_with_complete_snapshot_reconciles_to_ready(self):
        download = _BlockingDownload(error=OSError("late finalization error"))
        cached = False
        def model_status(_model):
            return {"model": "large-v3-turbo", "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                    "cached": cached, "cached_path": "/tmp/snapshot" if cached else ""}
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, app_data_dir=tmpdir, cache_dir=tmpdir, port=8774)
            app = create_app(config)
            client = TestClient(app)
            with mock.patch("app_backend.app.download_whisper_model", side_effect=download), mock.patch(
                "app_backend.app.whisper_model_status", side_effect=model_status
            ):
                client.post("/v1/runtime/whisper-models/large-v3-turbo/download")
                download.release.set()
                self.assertTrue(app.state.whisper_downloads.wait("large-v3-turbo", timeout=5))
                self.assertEqual(client.get("/v1/runtime/whisper-models/large-v3-turbo").json()["download"]["status"], "failed")
                cached = True
                ready = client.get("/v1/runtime/whisper-models/large-v3-turbo").json()
                self.assertTrue(ready["cached"])
                self.assertEqual(ready["download"]["status"], "completed")
                self.assertIsNone(ready["download"]["error"])


if __name__ == "__main__":
    unittest.main()


def test_stalled_download_can_cancel_or_retry(monkeypatch):
    from app_backend import whisper_downloads
    clock = [1]
    monkeypatch.setattr(whisper_downloads, "monotonic", lambda: clock[0])
    fake = _BlockingDownload(error=InterruptedError())
    manager = WhisperDownloadManager(fake)
    assert manager.cancel("m") is None
    manager.start("m")
    assert fake.progress_reported.wait(2)
    try:
        clock[0] += 11
        assert manager.status("m").stage == "stalled"
        assert manager.cancel("m").stage == "stopping"
        clock[0] += 11
        manager.cancel("m")
        assert manager.status("m").stage == "stopping_slow"
        manager.start("m")
        assert fake.calls == ["m"]
        assert manager._threads["m"].daemon
    finally:
        fake.release.set()
    assert manager.wait("m", 2)
    assert manager.cancel("m").status == "cancelled"
    assert manager.status("m").error is None
    fake._error = None
    manager.start("m")
    assert manager.wait("m", 2)
    assert manager.cancel("m").status == "completed"


def test_ready_wins_cancel():
    fake = _BlockingDownload(error=InterruptedError())
    manager = WhisperDownloadManager(fake)
    manager.start("m")
    assert fake.progress_reported.wait(2)
    manager.cancel("m")
    manager.complete_cached("m")
    fake.release.set()
    assert manager.wait("m", 2)
    assert manager.status("m").progress == 1


def test_completed_is_not_throttled_after_ready_progress(monkeypatch):
    monkeypatch.setattr("app_backend.whisper_downloads.monotonic", lambda: 10.)
    def download(model, *, progress_callback):
        progress_callback(dict(stage="ready", downloaded_bytes=100, total_bytes=100))
    manager = WhisperDownloadManager(download)
    manager.start("m")
    assert manager.wait("m", 2)
    assert manager.status("m").status == JobStatus.COMPLETED
    assert manager.status("m").progress == 1


def test_progress_monotonic_and_unknown(monkeypatch):
    from app_backend import whisper_downloads
    clock = [0.]
    monkeypatch.setattr(whisper_downloads, "monotonic", lambda: clock[0])
    seen = []
    def download(model, *, progress_callback):
        for size, total in ((0, 0), (80, 100), (5, 100), (100, 100)):
            clock[0] += .25
            progress_callback(dict(stage="downloading", downloaded_bytes=size, total_bytes=total))
            seen.append(manager.status(model).progress)
    manager = WhisperDownloadManager(download)
    manager.start("m")
    assert manager.wait("m", 2)
    assert seen == [None, .8, .8, .99]
    assert manager.status("m").progress == 1


def test_cancel_before_transfer_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("VOSTAVO_SESSION_TOKEN", "test-token")
    config = build_backend_runtime_config(app_data_dir=tmp_path, cache_dir=tmp_path, port=8774)
    app = create_app(config)
    waiting, release = threading.Event(), threading.Event()
    calls = []
    def download(model, *, progress_callback):
        waiting.set()
        release.wait(3)
        progress_callback({"stage": "checking_cache"})
        calls.append(model)
    url = "/v1/runtime/whisper-models/large-v3-turbo"
    with mock.patch("app_backend.app.WhisperTransfer.download", side_effect=download), mock.patch(
        "app_backend.app.whisper_model_status", return_value={"cached": False}
    ), TestClient(app, base_url="http://127.0.0.1:8774") as client:
        assert client.post(url+"/cancel").status_code == 401
        client.headers.update({"X-Vostavo-Session": "test-token"})
        assert client.post(url+"/download?cancellable=true").status_code == 202
        assert waiting.wait(2)
        for _ in range(2):
            assert client.post(url+"/cancel").json()["download"]["stage"] == "stopping"
        release.set()
        assert app.state.whisper_downloads.wait("large-v3-turbo", 2)
        assert not calls
        assert client.get(url).json()["download"]["status"] == "cancelled"


def test_throttled_progress_checks_cancel_on_every_chunk(monkeypatch):
    from app_backend import whisper_downloads
    clock = [0.]
    monkeypatch.setattr(whisper_downloads, "monotonic", lambda: clock[0])
    observed = []
    def download(model, *, progress_callback):
        for count in range(1, 101):
            clock[0] = count/100
            progress_callback(dict(stage="downloading", downloaded_bytes=count, total_bytes=100))
            observed.append(manager.status(model).downloaded_bytes)
        manager.cancel(model)
        progress_callback(dict(stage="downloading", downloaded_bytes=100))
        observed.append("missed cancellation")
    manager = WhisperDownloadManager(download)
    manager.start("m")
    assert manager.wait("m", 2)
    assert 3 <= len(set(observed)) <= 5
    assert len(observed) == 100
    assert manager.status("m").status == "cancelled"


def test_lock_timeouts_are_distinct_from_network_errors():
    from filelock import Timeout
    for name in ("partial.lock", "weights.lock"):
        fake = _BlockingDownload(error=Timeout(name))
        fake.release.set()
        manager = WhisperDownloadManager(fake)
        manager.start("m")
        assert manager.wait("m", 2)
        assert manager.status("m").error.code.value == "download_busy"


def test_quit_does_not_wait_for_transfer():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c", """
from threading import Event
from app_backend.whisper_downloads import WhisperDownloadManager
started = Event()
def download(model, *, progress_callback):
    started.set()
    Event().wait(60)
WhisperDownloadManager(download).start("model")
assert started.wait(2)
"""], check=True, timeout=15)
