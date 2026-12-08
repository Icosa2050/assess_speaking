import tempfile
import threading
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app_backend.app import create_app
from app_backend.config import build_backend_runtime_config
from app_backend.contracts import JobStatus
from app_backend.whisper_downloads import WhisperDownloadManager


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

        started = manager.start("small")
        self.assertIn(started.status, {JobStatus.QUEUED, JobStatus.RUNNING})
        self.assertTrue(download.progress_reported.wait(5))

        running = manager.status("small")
        self.assertEqual(running.status, JobStatus.RUNNING)
        self.assertEqual(running.stage, "downloading")
        self.assertEqual((running.downloaded_bytes, running.total_bytes), (100, 400))
        self.assertEqual((running.completed_files, running.total_files), (1, 4))
        self.assertAlmostEqual(running.progress, 0.25)

        download.release.set()
        self.assertTrue(manager.wait("small", timeout=5))
        finished = manager.status("small")
        self.assertEqual(finished.status, JobStatus.COMPLETED)
        self.assertEqual(finished.progress, 1.0)
        self.assertIsNone(finished.error)

    def test_concurrent_starts_share_one_download(self):
        download = _BlockingDownload()
        manager = WhisperDownloadManager(download)

        first = manager.start("medium")
        self.assertTrue(download.progress_reported.wait(5))
        second = manager.start("medium")

        self.assertEqual(first.started_at, second.started_at)
        self.assertEqual(download.calls, ["medium"])
        download.release.set()
        self.assertTrue(manager.wait("medium", timeout=5))
        self.assertEqual(download.calls, ["medium"])

    def test_failure_is_reported_and_retry_starts_a_new_job(self):
        failing = _BlockingDownload(error=OSError("network unreachable"))
        manager = WhisperDownloadManager(failing)

        manager.start("base")
        failing.release.set()
        self.assertTrue(manager.wait("base", timeout=5))
        failed = manager.status("base")
        self.assertEqual(failed.status, JobStatus.FAILED)
        self.assertEqual(failed.error.code.value, "runtime_error")
        self.assertEqual(failed.error.detail, "network unreachable")

        failing._error = None
        retried = manager.start("base")
        self.assertIn(retried.status, {JobStatus.QUEUED, JobStatus.RUNNING})
        self.assertTrue(manager.wait("base", timeout=5))
        self.assertEqual(manager.status("base").status, JobStatus.COMPLETED)
        self.assertEqual(failing.calls, ["base", "base"])

    def test_status_is_none_before_any_download(self):
        manager = WhisperDownloadManager(_BlockingDownload())
        self.assertIsNone(manager.status("small"))
        self.assertTrue(manager.wait("small", timeout=0))


class WhisperDownloadRouteTests(unittest.TestCase):
    def test_download_route_returns_immediately_and_status_route_reports_progress(self):
        download = _BlockingDownload()
        status_payload = {
            "model": "small",
            "repo_id": "Systran/faster-whisper-small",
            "cached": False,
            "cached_path": "",
            "recommended": False,
            "recommendation_reason": "",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config = build_backend_runtime_config(log_dir=tmpdir, port=8774)
            app = create_app(config)
            client = TestClient(app)
            with mock.patch("app_backend.app.download_whisper_model", side_effect=download), mock.patch(
                "app_backend.app.whisper_model_status", return_value=status_payload
            ):
                started = client.post("/v1/runtime/whisper-models/small/download")
                self.assertEqual(started.status_code, 202)
                self.assertIn(started.json()["download"]["status"], {"queued", "running"})
                self.assertTrue(download.progress_reported.wait(5))

                again = client.post("/v1/runtime/whisper-models/small/download")
                self.assertEqual(again.status_code, 202)
                self.assertEqual(again.json()["download"]["started_at"], started.json()["download"]["started_at"])

                polled = client.get("/v1/runtime/whisper-models/small").json()["download"]
                self.assertEqual(polled["status"], "running")
                self.assertEqual(polled["downloaded_bytes"], 100)
                self.assertEqual(polled["total_bytes"], 400)
                self.assertAlmostEqual(polled["progress"], 0.25)

                download.release.set()
                self.assertTrue(app.state.whisper_downloads.wait("small", timeout=5))
                done = client.get("/v1/runtime/whisper-models/small").json()["download"]
            self.assertEqual(done["status"], "completed")
            self.assertEqual(download.calls, ["small"])


if __name__ == "__main__":
    unittest.main()
