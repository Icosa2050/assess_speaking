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
