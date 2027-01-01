import json
import os
import signal
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app_backend.config import build_backend_runtime_config
from app_backend.contracts import AssessmentCreateRequest, AssessmentCreateResponse, ErrorCode, JobStatus
from app_backend.jobs import (
    AssessmentBusyError, AssessmentIdentityConflictError, AssessmentResumeRunningError, JobManager,
    CLOUD_LLM_RESPONSE_TIMEOUT_SEC, LOCAL_ASR_TIMEOUT_SEC, QUIET_WARNING_MARGIN_SEC, _job_worker, _read_json,
    _request_index_file, _update_job_file, _write_json, prunable_job_metadata_files,
)
from app_core.cloud_policy import locked_file
from assessment_runtime.runner import AssessmentRunResult
from test_schemas import _report_data


class BackendJobsTests(unittest.TestCase):
    @staticmethod
    def _receipt_order_request(request_id="first", fingerprint="a" * 64):
        return AssessmentCreateRequest(audio_id="aud_" + "a" * 32, request_id=request_id,
            resume_assessment_id="asmt_prior", sharing_fingerprint=fingerprint,
            whisper="tiny", provider="openrouter", llm_model="vendor/paid",
            expected_language="it", feedback_language="en", speaker_id="learner",
            task_family="free_monologue", theme="Trip", target_duration_sec=90,
            cloud_feedback_consent=True)

    def test_existing_receipt_wins_over_another_live_resume(self):
        for joined in (False, True):
            for other_route in (False, True):
                for final_status in ("completed", "failed", "cancelled"):
                    with self.subTest(joined=joined, other_route=other_route, status=final_status), \
                            tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
                        config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                        manager = JobManager(config)
                        first_id, second_id = "asmt_" + "a" * 32, "asmt_" + "b" * 32
                        first = self._receipt_order_request()
                        _write_json(config.jobs_dir / f"{first_id}.json", {
                            "assessment_id": first_id, "status": "running", "request": first.model_dump()})
                        receipt = first
                        if joined:
                            process = mock.Mock()
                            process.is_alive.return_value = True
                            manager._processes[first_id] = process
                            receipt = first.model_copy(update={"request_id": "joined"})
                            self.assertEqual(manager.submit(receipt).assessment_id, first_id)
                            manager._processes.pop(first_id)
                        else:
                            _write_json(_request_index_file(config.jobs_dir, first.request_id), {
                                "request_id": first.request_id, "assessment_id": first_id})
                        _write_json(config.jobs_dir / f"{first_id}.json", {
                            "assessment_id": first_id, "status": final_status, "request": first.model_dump()})
                        second = first.model_copy(update={"request_id": "second", **(
                            {"sharing_fingerprint": "b" * 64} if other_route else {})})
                        _write_json(config.jobs_dir / f"{second_id}.json", {
                            "assessment_id": second_id, "status": "running", "request": second.model_dump()})
                        process = mock.Mock()
                        process.is_alive.return_value = True
                        manager._processes[second_id] = process
                        with mock.patch.object(manager, "_submit") as submit:
                            replay = manager.submit(receipt)
                        self.assertEqual((replay.assessment_id, replay.status.value), (first_id, final_status))
                        submit.assert_not_called()

    def test_live_receipt_with_changed_route_names_its_running_job(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = self._receipt_order_request()
            running_id = "asmt_" + "a" * 32
            _write_json(config.jobs_dir / f"{running_id}.json", {
                "assessment_id": running_id, "status": "running", "request": request.model_dump()})
            _write_json(_request_index_file(config.jobs_dir, request.request_id), {
                "request_id": request.request_id, "assessment_id": running_id})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[running_id] = process
            self.assertEqual(manager.submit(request).assessment_id, running_id)
            with mock.patch.object(manager, "_submit") as submit, \
                    self.assertRaises(AssessmentResumeRunningError) as caught:
                manager.submit(request.model_copy(update={"sharing_fingerprint": "b" * 64}))
            self.assertEqual((caught.exception.assessment_id, caught.exception.provider,
                              caught.exception.model), (running_id, "openrouter", "vendor/paid"))
            submit.assert_not_called()

    def test_finished_receipt_with_changed_identity_stays_a_conflict(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            first = self._receipt_order_request()
            first_id, second_id = "asmt_" + "a" * 32, "asmt_" + "b" * 32
            _write_json(config.jobs_dir / f"{first_id}.json", {
                "assessment_id": first_id, "status": "completed", "request": first.model_dump()})
            _write_json(_request_index_file(config.jobs_dir, first.request_id), {
                "request_id": first.request_id, "assessment_id": first_id})
            second = first.model_copy(update={"request_id": "second"})
            _write_json(config.jobs_dir / f"{second_id}.json", {
                "assessment_id": second_id, "status": "running", "request": second.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[second_id] = process
            with mock.patch.object(manager, "_submit") as submit, \
                    self.assertRaises(AssessmentIdentityConflictError):
                manager.submit(first.model_copy(update={"sharing_fingerprint": "b" * 64}))
            submit.assert_not_called()

    def test_missing_joined_job_cannot_be_rebound_to_a_new_live_resume(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            first = self._receipt_order_request()
            joined = first.model_copy(update={"request_id": "joined"})
            first_id, second_id = "asmt_" + "a" * 32, "asmt_" + "b" * 32
            first_path = config.jobs_dir / f"{first_id}.json"
            _write_json(first_path, {"assessment_id": first_id, "status": "running",
                                     "request": first.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[first_id] = process
            self.assertEqual(manager.submit(joined).assessment_id, first_id)
            manager._processes.pop(first_id)
            first_path.unlink()
            second = first.model_copy(update={"request_id": "second"})
            _write_json(config.jobs_dir / f"{second_id}.json", {
                "assessment_id": second_id, "status": "running", "request": second.model_dump()})
            manager._processes[second_id] = process
            with mock.patch.object(manager, "_submit") as submit, \
                    self.assertRaisesRegex(AssessmentIdentityConflictError, "no longer available"):
                manager.submit(joined)
            submit.assert_not_called()

    def test_broken_or_symlinked_index_never_recovers_the_wrong_job(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink), tempfile.TemporaryDirectory() as app_dir, \
                    tempfile.TemporaryDirectory() as cache_dir:
                config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                manager = JobManager(config)
                running = self._receipt_order_request()
                running_id = "asmt_" + "a" * 32
                _write_json(config.jobs_dir / f"{running_id}.json", {
                    "assessment_id": running_id, "status": "running", "request": running.model_dump()})
                process = mock.Mock()
                process.is_alive.return_value = True
                manager._processes[running_id] = process
                incoming = running.model_copy(update={"request_id": "incoming"})
                index = _request_index_file(config.jobs_dir, incoming.request_id)
                index.parent.mkdir(parents=True, exist_ok=True)
                if symlink:
                    target = Path(cache_dir) / "unrelated.json"
                    _write_json(target, {"assessment_id": "asmt_" + "b" * 32})
                    index.symlink_to(target)
                else:
                    _write_json(index, {"assessment_id": "asmt_" + "b" * 32})
                with mock.patch.object(manager, "_submit") as submit:
                    if symlink:
                        self.assertEqual(manager.submit(incoming).assessment_id, running_id)
                        self.assertEqual(_read_json(target)["assessment_id"], "asmt_" + "b" * 32)
                        self.assertFalse(index.is_symlink())
                    else:
                        with self.assertRaises(AssessmentIdentityConflictError):
                            manager.submit(incoming)
                submit.assert_not_called()

    def test_changed_route_never_writes_a_joined_receipt(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            running = self._receipt_order_request()
            running_id = "asmt_" + "a" * 32
            _write_json(config.jobs_dir / f"{running_id}.json", {
                "assessment_id": running_id, "status": "running", "request": running.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[running_id] = process
            changed = running.model_copy(update={"request_id": "changed", "sharing_fingerprint": "b" * 64})
            with mock.patch.object(manager, "_submit") as submit, \
                    self.assertRaises(AssessmentResumeRunningError):
                manager.submit(changed)
            self.assertFalse(_request_index_file(config.jobs_dir, changed.request_id).exists())
            submit.assert_not_called()
            matching = running.model_copy(update={"request_id": "matching"})
            self.assertEqual(manager.submit(matching).assessment_id, running_id)
            self.assertIn("joined_identity_sha256", _read_json(
                _request_index_file(config.jobs_dir, matching.request_id)))

    def test_receipt_appearing_during_submit_wait_wins_over_a_new_live_resume(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            first = self._receipt_order_request()
            first_id, second_id = "asmt_" + "a" * 32, "asmt_" + "b" * 32
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["earlier"] = active

            def finish_wait(_duration):
                _write_json(config.jobs_dir / f"{first_id}.json", {
                    "assessment_id": first_id, "status": "completed", "request": first.model_dump()})
                _write_json(_request_index_file(config.jobs_dir, first.request_id), {
                    "request_id": first.request_id, "assessment_id": first_id})
                second = first.model_copy(update={"request_id": "second"})
                _write_json(config.jobs_dir / f"{second_id}.json", {
                    "assessment_id": second_id, "status": "running", "request": second.model_dump()})
                process = mock.Mock()
                process.is_alive.return_value = True
                manager._processes[second_id] = process
                active.clear()

            with mock.patch("app_backend.jobs.time.sleep", side_effect=finish_wait), \
                    mock.patch.object(manager, "_submit") as submit:
                self.assertEqual(manager.submit(first).assessment_id, first_id)
            submit.assert_not_called()

    def test_billable_fallback_is_saved_in_worker_job_snapshot(self):
        from app_backend.cloud_runtime import CloudRuntime
        from app_core.cloud_policy import CloudSettings
        from app_core.state import AppPreferences, ProviderConnection
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as app_dir, \
                    tempfile.TemporaryDirectory() as cache_dir:
                config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                manager = JobManager(config)
                upload = manager.register_upload(data=b"audio", filename="clip.wav")
                connections = [ProviderConnection(connection_id="free", provider_kind="openrouter",
                    default_model="vendor/free:free", secret_ref="fixture")]
                if enabled:
                    connections.append(ProviderConnection(connection_id="paid", provider_kind="openrouter",
                        default_model="vendor/paid", secret_ref="fixture"))
                settings = CloudSettings(openrouter_modes={"free": "free", **({"paid": "paid"} if enabled else {})},
                    fallback_connection_id="paid" if enabled else "", paid_fallback_enabled=enabled)
                state = SimpleNamespace(prefs=AppPreferences(connections=connections, active_connection_id="free"))
                runtime = CloudRuntime(app_dir, state, lambda _connection: "fixture", settings=settings)
                request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider="openrouter",
                    llm_model="vendor/free:free", expected_language="en", feedback_language="en",
                    speaker_id="test", task_family="generic", theme="test", target_duration_sec=90,
                    input_method="record")
                with mock.patch.object(manager._ctx, "Process") as process:
                    created = manager.submit(request, cloud_runtime=runtime)
                worker_request = process.call_args.kwargs["args"][1]
                saved = _read_json(config.jobs_dir / f"{created.assessment_id}.json")
                self.assertIs(worker_request["billable_fallback_authorized"], enabled)
                self.assertIs(saved["request"]["billable_fallback_authorized"], enabled)

    def test_parallel_resume_requests_reuse_one_live_job_even_with_different_ids(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = AssessmentCreateRequest(audio_id="saved-audio", request_id="resume-one",
                resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                feedback_language="en", speaker_id="learner", task_family="free_monologue", theme="Trip",
                target_duration_sec=90, cloud_feedback_consent=True)
            process = mock.Mock()
            process.is_alive.return_value = True
            dispatched = []

            def submit_once(next_request, **_kwargs):
                dispatched.append(next_request.request_id)
                _write_json(config.jobs_dir / "asmt_running.json", {"assessment_id": "asmt_running",
                    "status": "running", "request": next_request.model_dump()})
                manager._processes["asmt_running"] = process
                return AssessmentCreateResponse(assessment_id="asmt_running", status=JobStatus.RUNNING)

            with mock.patch.object(manager, "_submit", side_effect=submit_once):
                results = []
                workers = [threading.Thread(target=lambda item=item: results.append(manager.submit(item)))
                           for item in (request, request.model_copy(update={"request_id": "resume-two"}))]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(2)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            self.assertEqual([result.assessment_id for result in results], ["asmt_running", "asmt_running"])
            self.assertEqual(len(dispatched), 1)

    def test_joined_resume_receipt_replays_original_outcome_after_reply_is_lost(self):
        for changed_input in (None, "route", "practice"):
            for final_status in ("completed", "failed", "cancelled"):
                with self.subTest(changed_input=changed_input, final_status=final_status), \
                        tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
                    config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                    manager = JobManager(config)
                    original = AssessmentCreateRequest(audio_id="aud_" + "a" * 32, request_id="resume-one",
                        resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                        whisper="tiny", provider="openrouter", llm_model="vendor/paid",
                        expected_language="it", feedback_language="en", speaker_id="Private Learner Name",
                        task_family="free_monologue", theme="Private Topic", target_duration_sec=90,
                        prompt_text="Private Question", label="Private Label", notes="Private Notes",
                        cloud_feedback_consent=True)
                    joined = original.model_copy(update={"request_id": "resume-two", **(
                        {"sharing_fingerprint": "b" * 64} if changed_input == "route" else {}), **(
                        {"theme": "Different practice"} if changed_input == "practice" else {})})
                    running_id = "asmt_" + "b" * 32
                    path = config.jobs_dir / f"{running_id}.json"
                    _write_json(path, {"assessment_id": running_id, "status": "running",
                                       "request": original.model_dump()})
                    process = mock.Mock()
                    process.is_alive.return_value = True
                    manager._processes[running_id] = process
                    with mock.patch.object(manager, "_submit") as submit:
                        if changed_input:
                            with self.assertRaises(AssessmentBusyError):
                                manager.submit(joined)
                        else:
                            self.assertEqual(manager.submit(joined).assessment_id, running_id)
                        index_data = _read_json(_request_index_file(config.jobs_dir, joined.request_id))
                        if changed_input:
                            self.assertEqual(index_data, {})
                            submit.assert_not_called()
                            continue
                        self.assertEqual(set(index_data), {
                            "assessment_id", "joined_identity_sha256", "joined_lookup_sha256"})
                        for key in ("joined_identity_sha256", "joined_lookup_sha256"):
                            self.assertRegex(index_data[key], r"^[0-9a-f]{64}$")
                        index_text = json.dumps(index_data)
                        for private in ("Private Learner Name", "Private Topic", "Private Question",
                                        "Private Label", "Private Notes"):
                            self.assertNotIn(private, index_text)
                        submit.assert_not_called()
                        # The HTTP reply is lost. A has finished before request ID 2 is retried.
                        manager._processes.pop(running_id)
                        _write_json(path, {"assessment_id": running_id, "status": final_status,
                                           "request": original.model_dump()})
                        restarted = JobManager(config)
                        with mock.patch.object(restarted, "_submit") as restarted_submit:
                            replay = restarted.submit(joined)
                            self.assertEqual((replay.assessment_id, replay.status.value),
                                             (running_id, final_status))
                            restarted_submit.assert_not_called()
                        submit.assert_not_called()
                    self.assertEqual(restarted.lookup_assessment_request(joined.request_id,
                        audio_id=joined.audio_id, speaker_id=joined.speaker_id,
                        sharing_fingerprint=joined.sharing_fingerprint)["assessment_id"], running_id)

    def test_live_resume_with_changed_route_returns_job_to_open_or_cancel(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = AssessmentCreateRequest(audio_id="saved-audio", request_id="resume-one",
                resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                feedback_language="en", speaker_id="learner", task_family="free_monologue", theme="Trip",
                target_duration_sec=90, cloud_feedback_consent=True)
            _write_json(config.jobs_dir / "asmt_running.json", {"assessment_id": "asmt_running",
                "status": "running", "request": request.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes["asmt_running"] = process
            with mock.patch.object(manager, "_submit") as submit:
                for request_id in ("resume-one", "resume-two"):
                    with self.subTest(request_id=request_id), self.assertRaisesRegex(
                        AssessmentBusyError, "Feedback for this recording is still running"
                    ) as caught:
                        manager.submit(request.model_copy(update={"request_id": request_id,
                            "sharing_fingerprint": "b" * 64}))
                    self.assertEqual(getattr(caught.exception, "assessment_id", None), "asmt_running")
                    self.assertEqual(getattr(caught.exception, "provider", None), "openrouter")
                    self.assertEqual(getattr(caught.exception, "model", None), "vendor/paid")
            submit.assert_not_called()

    def test_live_resume_without_request_id_still_compares_the_route(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = self._receipt_order_request(request_id="", fingerprint="a" * 64)
            _write_json(config.jobs_dir / "asmt_running.json", {"assessment_id": "asmt_running",
                "status": "running", "request": request.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes["asmt_running"] = process
            with mock.patch.object(manager, "_submit") as submit:
                self.assertEqual(manager.submit(request).assessment_id, "asmt_running")
                with self.assertRaises(AssessmentResumeRunningError):
                    manager.submit(request.model_copy(update={"sharing_fingerprint": "b" * 64}))
            submit.assert_not_called()

    def _assert_live_resume_joins_across_cached_only(self, request_id: str):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            running = self._receipt_order_request().model_copy(update={"cached_only": True})
            running_id = "asmt_" + "a" * 32
            path = config.jobs_dir / f"{running_id}.json"
            _write_json(path, {"assessment_id": running_id, "status": "running",
                               "request": running.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[running_id] = process
            incoming = running.model_copy(update={"request_id": request_id, "cached_only": False})
            with mock.patch.object(manager, "_submit") as submit:
                self.assertEqual(manager.submit(incoming).assessment_id, running_id)
            submit.assert_not_called()
            self.assertTrue(_read_json(path)["request"]["cached_only"])
            if request_id:
                receipt = _read_json(_request_index_file(config.jobs_dir, request_id))
                self.assertEqual(receipt["assessment_id"], running_id)
                self.assertIn("joined_identity_sha256", receipt)

    def test_live_resume_without_request_id_ignores_cached_only(self):
        self._assert_live_resume_joins_across_cached_only("")

    def test_live_resume_with_new_request_id_ignores_cached_only_and_saves_receipt(self):
        self._assert_live_resume_joins_across_cached_only("joined")

    def test_page_restart_with_a_new_resume_id_finds_the_running_worker(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = AssessmentCreateRequest(audio_id="saved-audio", request_id="before-page-restart",
                resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                feedback_language="en", speaker_id="learner", task_family="free_monologue", theme="Trip",
                target_duration_sec=90, cloud_feedback_consent=True)
            _write_json(config.jobs_dir / "asmt_running.json", {"assessment_id": "asmt_running",
                "status": "running", "request": request.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes["asmt_running"] = process
            with mock.patch.object(manager, "_submit") as submit:
                reopened = manager.submit(request.model_copy(update={"request_id": "after-page-restart"}))
            self.assertEqual(reopened.assessment_id, "asmt_running")
            submit.assert_not_called()

    def test_live_resume_does_not_expose_another_learner_job(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = AssessmentCreateRequest(audio_id="saved-audio", request_id="resume-one",
                resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                feedback_language="en", speaker_id="learner-one", task_family="free_monologue", theme="Trip",
                target_duration_sec=90, cloud_feedback_consent=True)
            _write_json(config.jobs_dir / "asmt_running.json", {"assessment_id": "asmt_running",
                "status": "running", "request": request.model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes["asmt_running"] = process
            with self.assertRaises(AssessmentBusyError) as caught:
                manager.submit(request.model_copy(update={"request_id": "resume-two", "speaker_id": "learner-two"}))
            self.assertNotIsInstance(caught.exception, AssessmentIdentityConflictError)
            self.assertFalse(hasattr(caught.exception, "assessment_id"))

    def test_dead_resume_worker_is_reconciled_before_a_new_send(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            request = AssessmentCreateRequest(audio_id="saved-audio", request_id="new-resume",
                resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                feedback_language="en", speaker_id="learner", task_family="free_monologue", theme="Trip",
                target_duration_sec=90, cloud_feedback_consent=True)
            _write_json(config.jobs_dir / "asmt_dead.json", {"assessment_id": "asmt_dead",
                "status": "running", "request": request.model_copy(update={"request_id": "old-resume"}).model_dump()})
            process = mock.Mock()
            process.is_alive.return_value = False
            process.exitcode = 1
            manager._processes["asmt_dead"] = process
            with mock.patch.object(manager, "_submit", return_value="new-job") as submit:
                self.assertEqual(manager.submit(request), "new-job")
            self.assertEqual(_read_json(config.jobs_dir / "asmt_dead.json")["status"], "failed")
            submit.assert_called_once()

    def test_stopped_resume_worker_allows_a_new_request(self):
        for stopped_status in ("failed", "cancelled"):
            with self.subTest(stopped_status=stopped_status), tempfile.TemporaryDirectory() as app_dir, \
                    tempfile.TemporaryDirectory() as cache_dir:
                config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                manager = JobManager(config)
                request = AssessmentCreateRequest(audio_id="saved-audio", request_id="resume-one",
                    resume_assessment_id="asmt_prior", sharing_fingerprint="a" * 64,
                    whisper="tiny", provider="openrouter", llm_model="vendor/paid", expected_language="it",
                    feedback_language="en", speaker_id="learner", task_family="free_monologue", theme="Trip",
                    target_duration_sec=90, cloud_feedback_consent=True)
                _write_json(config.jobs_dir / "asmt_stopped.json", {"assessment_id": "asmt_stopped",
                    "status": stopped_status, "request": request.model_dump()})
                with mock.patch.object(manager, "_submit", return_value="new-job") as submit:
                    self.assertEqual(manager.submit(request.model_copy(update={"request_id": "resume-two"})), "new-job")
                submit.assert_called_once()

    def test_old_graded_coaching_never_sends_to_paid_tutor(self):
        from app_backend.cloud_runtime import CloudRuntime
        from app_core.cloud_policy import CloudSettings
        from app_core.state import AppPreferences, ProviderConnection
        cases = (
            ("openrouter", "vendor/paid", "", False, True, True),
            ("groq", "model", "", False, True, True),
            ("xai", "model", "", False, True, True),
            ("openai_compatible", "model", "https://example.org/v1", False, True, True),
            ("openrouter", "vendor/free:free", "", True, True, True),
            ("openrouter", "vendor/free:free", "", False, True, False),
            ("chatgpt", "model", "", False, True, False),
            ("ollama", "model", "https://ollama.com/api", False, True, False),
            ("ollama", "model", "http://127.0.0.1:11434", False, True, False),
            ("openai_compatible", "model", "http://127.0.0.1:1234/v1", False, True, False),
            ("groq", "model", "", False, False, True),
            ("openai_compatible", "model", "https://example.org/v1", False, False, True),
            ("ollama", "model", "http://127.0.0.1:11434", False, False, False),
        )
        for provider, primary_model, base_url, fallback, managed, blocked in cases:
            with self.subTest(provider=provider, primary_model=primary_model, fallback=fallback,
                              managed=managed), \
                    tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
                config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                manager = JobManager(config)
                upload = manager.register_upload(data=b"audio", filename="clip.wav")
                report = _report_data()
                report["metrics"]["duration_sec"] = 90
                report["checks"]["content_validity_pass"] = True
                report["warnings"] = ["coaching_unavailable"]
                retained = {"report": report, "metrics": report["metrics"], "transcript_full": "Saved transcript"}
                _write_json(config.jobs_dir / "asmt_prior.json", {"status": "completed",
                    "request": {"audio_id": upload.audio_id}, "payload": retained})
                primary = ProviderConnection(connection_id="source", provider_kind=provider,
                    default_model=primary_model, base_url=base_url, secret_ref="fixture")
                connections = [primary]
                if fallback:
                    connections.append(ProviderConnection(connection_id="paid", provider_kind="openrouter",
                        default_model="vendor/paid", secret_ref="fixture"))
                settings = CloudSettings(openrouter_modes={"source": "free" if primary_model.endswith(":free") else "paid",
                    **({"paid": "paid"} if fallback else {})}, fallback_connection_id="paid" if fallback else "",
                    paid_fallback_enabled=fallback)
                state = SimpleNamespace(prefs=AppPreferences(connections=connections, active_connection_id="source"))
                runtime = CloudRuntime(app_dir, state, lambda _connection: "fixture", settings=settings) if managed else None
                request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider=provider,
                    llm_model=primary_model, expected_language="en", feedback_language="en", speaker_id="test",
                    task_family="generic", theme="test", target_duration_sec=90, input_method="record",
                    resume_assessment_id="asmt_prior", llm_base_url=base_url)
                with mock.patch.object(manager._ctx, "Process") as process:
                    if blocked:
                        with self.assertRaisesRegex(ValueError, "older result can't be completed"):
                            manager.submit(request, cloud_runtime=runtime)
                        if provider == "openrouter" and primary_model == "vendor/paid":
                            with self.assertRaisesRegex(ValueError, "Choose a Tutor model"):
                                manager.submit(request.model_copy(update={"llm_model": None}), cloud_runtime=runtime)
                            if runtime:
                                runtime.primary.default_model = None
                                with self.assertRaisesRegex(ValueError, "Choose a Tutor model"):
                                    manager.submit(request, cloud_runtime=runtime)
                        process.assert_not_called()
                        self.assertEqual(list(config.jobs_dir.glob("*.json")), [config.jobs_dir / "asmt_prior.json"])
                        self.assertEqual(_read_json(config.jobs_dir / "asmt_prior.json")["payload"], retained)
                    else:
                        manager.submit(request, cloud_runtime=runtime)
                        process.assert_called_once()

    def test_resume_preserves_cached_only(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"audio", filename="clip.wav")
            request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="large-v3-turbo",
                provider="chatgpt_handoff", llm_model="", expected_language="en", feedback_language="en",
                speaker_id="test", task_family="generic", theme="test", target_duration_sec=90, cached_only=True)
            with mock.patch.object(manager._ctx, "Process") as spawn:
                created = manager.submit(request)
                job, payload, audio = spawn.call_args.kwargs["args"][:3]
                self.assertTrue(_read_json(Path(job))["request"]["cached_only"])
                with (
                    mock.patch("app_backend.jobs.validate_audio_duration", return_value=90),
                    mock.patch("assess_speaking.load_audio_features", return_value={"duration_sec": 90}),
                    mock.patch("assessment_runtime.asr._resolve_cached_model_path", return_value=None),
                    mock.patch("assessment_runtime.asr.WhisperModel") as model,
                ):
                    _job_worker(job, payload, audio)
                model.assert_not_called()
                failed = _read_json(Path(job))
                self.assertEqual(failed["status"], "failed")
                self.assertEqual(failed["error"]["code"], "missing_whisper_model")
                self.assertTrue(Path(audio).is_file())
            restarted = JobManager(config)
            resume = request.model_copy(update={"resume_assessment_id": created.assessment_id,
                                                "request_id": "retry", "cached_only": False})
            with mock.patch.object(restarted._ctx, "Process") as spawn:
                retried = restarted.submit(resume)
                job, payload, _ = spawn.call_args.kwargs["args"][:3]
                self.assertTrue(payload["cached_only"])
                self.assertTrue(_read_json(Path(job))["request"]["cached_only"])
                self.assertEqual(restarted.submit(resume).assessment_id, retried.assessment_id)
                spawn.assert_called_once()

    def test_completed_graded_resume_passes_saved_report_only_to_worker(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"audio", filename="clip.wav")
            report = _report_data()
            report["metrics"]["duration_sec"] = 90.0
            report["checks"]["content_validity_pass"] = True
            report["warnings"] = ["coaching_unavailable"]
            retained = {"report": report, "metrics": report["metrics"],
                        "transcript_full": "A saved transcript", "report_path": str(Path(app_dir) / "saved.json")}
            _write_json(config.jobs_dir / "asmt_prior.json", {
                "status": "completed", "request": {"audio_id": upload.audio_id},
                "payload": retained,
            })
            request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider="ollama",
                llm_model="new-model", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90, input_method="record",
                resume_assessment_id="asmt_prior")
            process = mock.Mock()
            process.is_alive.return_value = False
            with mock.patch.object(manager._ctx, "Process", return_value=process) as create_process:
                created = manager.submit(request)
            worker_request = create_process.call_args.kwargs["args"][1]
            self.assertEqual(worker_request["coaching_resume_payload"], retained)
            self.assertEqual(worker_request["input_method"], "record")
            saved_job = _read_json(config.jobs_dir / f"{created.assessment_id}.json")
            self.assertEqual(saved_job["request"]["input_method"], "record")
            self.assertNotIn("coaching_resume_payload", saved_job["request"])
            report["warnings"] = []
            _write_json(config.jobs_dir / "asmt_prior.json", {
                "status": "completed", "request": {"audio_id": upload.audio_id},
                "payload": retained,
            })
            with self.assertRaisesRegex(ValueError, "no resumable coaching"):
                manager.submit(request)
            report["rubric"] = None
            report["warnings"] = ["llm_unavailable"]
            _write_json(config.jobs_dir / "asmt_prior.json", {
                "status": "completed", "request": {"audio_id": upload.audio_id},
                "payload": retained,
            })
            with self.assertRaisesRegex(ValueError, "estimate is preserved"):
                manager.submit(request)
            self.assertEqual(_read_json(config.jobs_dir / "asmt_prior.json")["payload"]["report"]["scores"]["final"], 3.7)

    @mock.patch("app_backend.jobs.validate_audio_duration")
    @mock.patch("app_backend.jobs.execute_assessment_run", side_effect=RuntimeError("coaching retry failed"))
    def test_failed_coaching_retry_exposes_original_grade_without_replacing_report(self, _run, _duration):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            report = _report_data()
            report["metrics"]["duration_sec"] = 90.0
            report["checks"]["content_validity_pass"] = True
            report["warnings"] = ["coaching_unavailable"]
            retained = {"report": report, "metrics": report["metrics"],
                        "report_path": str(root / "graded.json")}
            report_file = root / "graded.json"
            report_file.write_text(json.dumps(retained), encoding="utf-8")
            job_file = root / "retry.json"
            _write_json(job_file, {"status": "queued", "payload": None})
            _job_worker(str(job_file), {
                "whisper": "tiny", "provider": "ollama", "llm_model": "new-model",
                "theme": "travel", "task_family": "generic", "speaker_id": "test",
                "target_duration_sec": 90, "log_dir": str(root), "input_method": "record",
                "coaching_resume_payload": retained,
            }, str(root / "clip.wav"))
            _duration.assert_called_once_with(root / "clip.wav", input_method="record")
            failed = _read_json(job_file)
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["payload"]["report"]["scores"]["final"], 3.7)
            self.assertEqual(failed["report_path"], str(report_file))
            self.assertEqual(failed["summary"]["score_overall"], 3.7)
            self.assertEqual(json.loads(report_file.read_text()), retained)

    def test_cloud_submit_persists_deadline_inputs(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"audio", filename="clip.wav")
            request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider="chatgpt",
                llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90)
            cloud = SimpleNamespace(primary=None, settings=SimpleNamespace(asr_provider="groq", asr_model="whisper"))
            process = mock.Mock()
            process.is_alive.return_value = False
            with mock.patch.object(manager._ctx, "Process", return_value=process):
                created = manager.submit(request, cloud_runtime=cloud)
            job_file = config.jobs_dir / f"{created.assessment_id}.json"
            payload = json.loads(job_file.read_text(encoding="utf-8"))
            self.assertTrue(payload["request"]["cloud_broker"])
            self.assertEqual(payload["request"]["asr_provider"], "groq")
            self.assertNotIn("llm_api_key", payload["request"])
            manager._processes.pop(created.assessment_id)
            payload["status"] = "running"
            payload["phase"] = "transcribing"
            job_file.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(manager.get_status(created.assessment_id).quiet_warning_after_sec, 660 + QUIET_WARNING_MARGIN_SEC)

    def test_cancel_provider_attempts_every_matching_job_before_reporting_busy(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            for assessment_id in ("asmt_one", "asmt_two"):
                (config.jobs_dir / f"{assessment_id}.json").write_text(json.dumps({
                    "request": {"provider": "chatgpt"}, "status": "running"}), encoding="utf-8")
                manager._processes[assessment_id] = mock.Mock()
            with mock.patch.object(manager, "cancel", side_effect=[AssessmentBusyError("still stopping"), None]) as cancel:
                with self.assertRaises(AssessmentBusyError):
                    manager.cancel_provider("chatgpt")
            self.assertEqual([call.args[0] for call in cancel.call_args_list], ["asmt_one", "asmt_two"])

    def test_active_cloud_call_keeps_provider_busy_after_worker_exit(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            assessment_id = "asmt_cloud_pending"
            (config.jobs_dir / f"{assessment_id}.json").write_text(json.dumps({
                "request": {"provider": "chatgpt"}, "status": "cancelled"}), encoding="utf-8")
            active = threading.Event()
            active.set()
            manager._active_cloud_requests[assessment_id] = active
            self.assertTrue(manager.has_active_provider("chatgpt"))
            with self.assertRaises(AssessmentBusyError):
                manager.cancel_provider("chatgpt")
            active.clear()
            self.assertFalse(manager.has_active_provider("chatgpt"))

    def test_finishing_cloud_services_prune_request_events(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            for index in range(20):
                assessment_id = f"asmt_cloud_{index}"
                active = threading.Event()
                manager._active_cloud_requests[assessment_id] = active
                state = {"alive": True}
                process = mock.Mock()
                process.is_alive.side_effect = lambda: state["alive"]
                channel = mock.Mock()
                channel.recv.return_value = {"rpc_id": index}

                def finish(_message):
                    self.assertTrue(active.is_set())
                    state["alive"] = False
                    return "done"

                runtime = SimpleNamespace(handle=finish)
                manager._serve_cloud(process, channel, runtime, active)
                channel.send.assert_called_once_with({"value": "done", "rpc_id": index})
                channel.close.assert_called_once()
                self.assertNotIn(assessment_id, manager._active_cloud_requests)
            self.assertEqual(manager._active_cloud_requests, {})

    def test_cloud_service_error_prunes_only_its_event_even_if_channel_close_fails(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            active = threading.Event()
            other = threading.Event()
            other.set()
            manager._active_cloud_requests.update({"asmt_error": active, "asmt_other": other})
            state = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state["alive"]
            channel = mock.Mock()
            channel.recv.return_value = {"rpc_id": "error"}
            channel.close.side_effect = OSError("pipe close failed")

            def fail(_message):
                self.assertTrue(active.is_set())
                state["alive"] = False
                raise RuntimeError("private provider failure")

            with self.assertRaisesRegex(OSError, "pipe close failed"):
                manager._serve_cloud(process, channel, SimpleNamespace(handle=fail), active)
            channel.send.assert_called_once_with({"error": "Cloud request failed. Your recording and completed stages are retained.", "rpc_id": "error"})
            self.assertFalse(active.is_set())
            self.assertEqual(manager._active_cloud_requests, {"asmt_other": other})

    def test_groq_asr_local_ollama_context_error_survives_cloud_broker(self):
        from app_backend.cloud_runtime import CloudRuntime
        from app_core.cloud_policy import CloudSettings
        from app_core.state import AppPreferences, ProviderConnection
        from assessment_runtime.cloud_transport import completion
        from assessment_runtime.llm_client import (LLMClientError, OllamaContextTooLongError,
                                                   OLLAMA_TOO_LONG_MESSAGE)

        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            local = ProviderConnection(connection_id="local", provider_kind="ollama", default_model="fixture",
                                       base_url="http://localhost:11434/v1", is_local=True)
            groq = ProviderConnection(connection_id="groq", provider_kind="groq", default_model="whisper-large-v3")
            state = SimpleNamespace(prefs=AppPreferences(connections=[local, groq], active_connection_id="local"))
            runtime = CloudRuntime(app_dir, state, lambda _connection: "", settings=CloudSettings(
                asr_provider="groq", asr_connection_id="groq"))
            self.assertEqual(runtime.settings.asr_provider, "groq")
            message = {"rpc_id": "context", "operation": "completion", "provider": "ollama", "model": "fixture",
                       "prompt": "long learner transcript", "timeout": 12}
            state_flag = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state_flag["alive"]
            channel = mock.Mock()
            channel.poll.return_value = True
            channel.recv.return_value = message
            channel.send.side_effect = lambda _reply: state_flag.update(alive=False)
            with mock.patch("assessment_runtime.llm_client._post_json", side_effect=LLMClientError(
                'HTTP 400: {"error":"the prompt is longer than the context length currently available to the model"}')):
                manager._serve_cloud(process, channel, runtime, threading.Event())
            broker_reply = channel.send.call_args.args[0]
            self.assertEqual(broker_reply, {"error": OLLAMA_TOO_LONG_MESSAGE,
                                            "error_type": "ollama_context_too_long", "rpc_id": "context",
                                            "status": None, "cost_usd": None})

            # The worker must reconstruct the safe type; otherwise run_assessment
            # would see a generic LLMClientError and lose its warning code.
            job_file = Path(app_dir) / "broker-job.json"
            _write_json(job_file, {"assessment_id": "broker-job", "status": "queued"})
            credentials = mock.Mock()
            credentials.poll.return_value = True
            credentials.recv.side_effect = lambda: {**broker_reply,
                "rpc_id": credentials.send.call_args.args[0]["rpc_id"]}
            observed = []
            def execute(request, **_kwargs):
                import assess_speaking
                self.assertEqual(request.asr_provider, "groq")
                self.assertTrue(request.cloud_broker)
                with self.assertRaises(OllamaContextTooLongError) as caught:
                    completion.get()(message)
                observed.append(str(caught.exception))
                results = []
                for language, words in (("en", "I visited my family last summer"),
                                        ("it", "Ho visitato la mia famiglia questa estate")):
                    asr = {"text": words, "detected_language": language, "language_probability": 0.99,
                           "compute_type_used": "default", "compute_fallback_used": False,
                           "words": [{"t0": i * 5.0, "t1": (i + 1) * 5.0, "text": word}
                                     for i, word in enumerate(words.split())]}
                    with mock.patch.object(assess_speaking, "load_audio_features",
                                           return_value={"duration_sec": 60.0, "pauses": []}):
                        result = assess_speaking.run_assessment(
                            Path(app_dir) / "take.wav", provider="ollama", llm_model="fixture",
                            asr_provider="groq", cloud_asr=lambda: asr, cloud_broker=True,
                            llm_base_url="http://localhost:11434/v1", expected_language=language,
                            feedback_language=language, min_word_count=1, target_duration_sec=60.0)
                    self.assertIn("llm_context_too_long", result["report"]["warnings"])
                    self.assertIn(OLLAMA_TOO_LONG_MESSAGE, result["report"]["errors"])
                    self.assertEqual(result["transcript_full"], words)
                    results.append(result)
                return AssessmentRunResult(meta={}, output=results[-1], stdout_json="{}",
                                           report=results[-1]["report"], report_path=None,
                                           saved_payload=results[-1])
            with mock.patch("app_backend.jobs.validate_audio_duration"), \
                 mock.patch("app_backend.jobs.execute_assessment_run", side_effect=execute):
                _job_worker(str(job_file), {"cloud_broker": True, "asr_provider": "groq", "whisper": "tiny",
                    "provider": "ollama", "llm_model": "fixture", "theme": "travel", "task_family": "generic",
                    "speaker_id": "test", "target_duration_sec": 90, "log_dir": app_dir,
                    "input_method": "record"}, str(Path(app_dir) / "take.wav"), credentials)
            self.assertEqual(observed, [OLLAMA_TOO_LONG_MESSAGE])
            self.assertEqual(_read_json(job_file)["status"], "completed")
            self.assertIn("llm_context_too_long", _read_json(job_file)["payload"]["report"]["warnings"])

            # Other LLMClientError values still cannot expose provider bodies.
            state_flag["alive"] = True
            channel.send.reset_mock()
            with mock.patch.object(runtime, "handle", side_effect=LLMClientError("HTTP 401 private provider body")):
                manager._serve_cloud(process, channel, runtime, threading.Event())
            self.assertEqual(channel.send.call_args.args[0], {
                "error": "Cloud request failed. Your recording and completed stages are retained.",
                "rpc_id": "context"})

    def test_cloud_wait_releases_submit_and_retention_locks_then_rechecks(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["asmt_finishing"] = active
            waiting = threading.Event()
            resume = threading.Event()
            retention_acquired = threading.Event()
            outcomes = []
            request = AssessmentCreateRequest(audio_id="unused", whisper="tiny", provider="ollama",
                llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90)

            def pause_wait(_seconds):
                waiting.set()
                self.assertTrue(resume.wait(2))

            def take_retention_lock():
                with locked_file(config.jobs_dir / "retention.lock"):
                    retention_acquired.set()

            with mock.patch("app_backend.jobs.time.sleep", side_effect=pause_wait), mock.patch.object(
                manager, "_submit", return_value="admitted"
            ) as submit:
                worker = threading.Thread(target=lambda: outcomes.append(manager.submit(request)))
                worker.start()
                try:
                    self.assertTrue(waiting.wait(2))
                    self.assertTrue(manager._submit_lock.acquire(blocking=False))
                    manager._submit_lock.release()
                    retention = threading.Thread(target=take_retention_lock)
                    retention.start()
                    self.assertTrue(retention_acquired.wait(1))
                finally:
                    active.clear()
                    resume.set()
                    worker.join(2)
                    if "retention" in locals():
                        retention.join(2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(outcomes, ["admitted"])
            submit.assert_called_once()

    def test_cached_only_does_not_change_create_or_resume_replay_identity(self):
        with tempfile.TemporaryDirectory() as root:
            config = build_backend_runtime_config(app_data_dir=root, cache_dir=Path(root) / "cache", port=8767)
            manager = JobManager(config)
            path = config.jobs_dir / "asmt_existing.json"
            with mock.patch.object(manager, "_submit") as submit:
                for resume in ("", "asmt_prior"):
                    for cached_only in (False, True):
                        request = AssessmentCreateRequest(audio_id="same-audio", request_id="same-id",
                            whisper="tiny", provider="ollama", llm_model="test", expected_language="en",
                            feedback_language="en", speaker_id="test", task_family="generic", theme="test",
                            target_duration_sec=90, resume_assessment_id=resume, cached_only=cached_only)
                        _write_json(path, {"assessment_id": "asmt_existing", "status": "running",
                                           "request": request.model_dump()})
                        replay = request.model_copy(update={"cached_only": not cached_only})
                        with self.subTest(resume=resume, old=cached_only):
                            self.assertEqual(manager.submit(replay).assessment_id, "asmt_existing")
                            with self.assertRaises(AssessmentIdentityConflictError):
                                manager.submit(replay.model_copy(update={"audio_id": "other"}))
                            self.assertEqual(_read_json(path)["request"]["cached_only"], cached_only)
                submit.assert_not_called()

    def test_legacy_request_replay_defaults_missing_input_method(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            legacy_request = AssessmentCreateRequest(audio_id="same-audio", request_id="legacy-submit", whisper="tiny",
                provider="ollama", llm_model="test", expected_language="en", feedback_language="en",
                speaker_id="test", task_family="generic", theme="test", target_duration_sec=90).model_dump(
                    exclude={"input_method", "cached_only"})
            _write_json(config.jobs_dir / "asmt_legacy.json", {
                "assessment_id": "asmt_legacy", "status": "queued", "request": legacy_request,
            })
            replay = AssessmentCreateRequest.model_validate(legacy_request)
            self.assertEqual(replay.input_method, "upload")
            with mock.patch.object(manager, "_submit") as submit:
                response = manager.submit(replay)
                self.assertEqual(response.assessment_id, "asmt_legacy")
                self.assertEqual(response.status, JobStatus.QUEUED)
                submit.assert_not_called()
                with self.assertRaises(AssessmentIdentityConflictError):
                    manager.submit(replay.model_copy(update={"input_method": "record"}))
                submit.assert_not_called()

    def test_cloud_wait_rechecks_request_id_before_starting_another_worker(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["asmt_finishing"] = active
            waiting = threading.Event()
            resume = threading.Event()
            outcomes = []
            request = AssessmentCreateRequest(audio_id="same-audio", request_id="same-submit", whisper="tiny",
                provider="ollama", llm_model="test", expected_language="en", feedback_language="en",
                speaker_id="test", task_family="generic", theme="test", target_duration_sec=90)

            def pause_wait(_seconds):
                waiting.set()
                self.assertTrue(resume.wait(2))

            with mock.patch("app_backend.jobs.time.sleep", side_effect=pause_wait), mock.patch.object(manager, "_submit") as submit:
                worker = threading.Thread(target=lambda: outcomes.append(manager.submit(request)))
                worker.start()
                try:
                    self.assertTrue(waiting.wait(2))
                    _write_json(config.jobs_dir / "asmt_accepted.json", {
                        "assessment_id": "asmt_accepted", "status": "queued", "request": request.model_dump(),
                    })
                finally:
                    active.clear()
                    resume.set()
                    worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(outcomes[0].assessment_id, "asmt_accepted")
            submit.assert_not_called()

    def test_cloud_wait_scans_metadata_only_on_entry_and_before_admission(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            old_job = config.jobs_dir / "asmt_old.json"
            _write_json(old_job, {"assessment_id": "asmt_old", "status": "failed", "request": {"request_id": "other"}})
            request = AssessmentCreateRequest(audio_id="unused", request_id="new-submit", whisper="tiny",
                provider="ollama", llm_model="test", expected_language="en", feedback_language="en",
                speaker_id="test", task_family="generic", theme="test", target_duration_sec=90)
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["asmt_finishing"] = active
            reads = []
            pauses = []
            read_json = _read_json

            def counted_read(path):
                if path == old_job:
                    reads.append(path)
                return read_json(path)

            def finish_after_three_ticks(_seconds):
                pauses.append(True)
                if len(pauses) == 3:
                    active.clear()

            with mock.patch("app_backend.jobs._read_json", side_effect=counted_read), mock.patch(
                "app_backend.jobs.time.sleep", side_effect=finish_after_three_ticks
            ), mock.patch.object(manager, "_submit", return_value="admitted"):
                self.assertEqual(manager.submit(request), "admitted")
            self.assertEqual(len(pauses), 3)
            self.assertEqual(len(reads), 2)

    def test_two_waiting_submits_share_one_accepted_request(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["asmt_finishing"] = active
            request = AssessmentCreateRequest(audio_id="same-audio", request_id="same-submit", whisper="tiny",
                provider="ollama", llm_model="test", expected_language="en", feedback_language="en",
                speaker_id="test", task_family="generic", theme="test", target_duration_sec=90)
            both_waiting = threading.Event()
            resume = threading.Event()
            count_lock = threading.Lock()
            wait_count = 0
            outcomes = []

            def pause_wait(_seconds):
                nonlocal wait_count
                with count_lock:
                    wait_count += 1
                    if wait_count == 2:
                        both_waiting.set()
                self.assertTrue(resume.wait(2))

            def accept(_request, **_kwargs):
                _write_json(config.jobs_dir / "asmt_accepted.json", {
                    "assessment_id": "asmt_accepted", "status": "queued", "request": request.model_dump(),
                })
                return AssessmentCreateResponse(assessment_id="asmt_accepted", status=JobStatus.QUEUED)

            with mock.patch("app_backend.jobs.time.sleep", side_effect=pause_wait), mock.patch.object(
                manager, "_submit", side_effect=accept
            ) as submit:
                workers = [threading.Thread(target=lambda: outcomes.append(manager.submit(request))) for _ in range(2)]
                for worker in workers:
                    worker.start()
                try:
                    self.assertTrue(both_waiting.wait(2))
                finally:
                    active.clear()
                    resume.set()
                    for worker in workers:
                        worker.join(2)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            self.assertEqual([outcome.assessment_id for outcome in outcomes], ["asmt_accepted", "asmt_accepted"])
            submit.assert_called_once()

    def test_real_cloud_service_blocks_retry_for_two_seconds_until_paid_call_finishes(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            assessment_id = "asmt_paid"
            _write_json(config.jobs_dir / f"{assessment_id}.json", {
                "assessment_id": assessment_id, "status": "running", "phase": "scoring_rubric",
                "request": {"provider": "chatgpt", "audio_id": "same-audio"},
            })
            state = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state["alive"]
            process.terminate.side_effect = lambda: state.update(alive=False)
            manager._processes[assessment_id] = process
            active = threading.Event()
            manager._active_cloud_requests[assessment_id] = active
            channel = mock.Mock()
            channel.recv.return_value = {"rpc_id": "paid"}
            handling = threading.Event()
            release = threading.Event()

            def handle(_message):
                handling.set()
                self.assertTrue(release.wait(5))
                return "finished"

            service = threading.Thread(target=manager._serve_cloud,
                args=(process, channel, SimpleNamespace(handle=handle), active))
            service.start()
            try:
                self.assertTrue(handling.wait(2))
                self.assertTrue(manager.has_active_provider("chatgpt"))
                self.assertEqual(manager.cancel(assessment_id).status, JobStatus.CANCELLED)
                request = AssessmentCreateRequest(audio_id="same-audio", whisper="tiny", provider="ollama",
                    llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                    task_family="generic", theme="test", target_duration_sec=90)
                with mock.patch.object(manager, "_submit", return_value="admitted") as submit:
                    started = time.monotonic()
                    with self.assertRaisesRegex(AssessmentBusyError, "provider request is still finishing"):
                        manager.submit(request)
                    elapsed = time.monotonic() - started
                    self.assertGreaterEqual(elapsed, 1.8)
                    self.assertLess(elapsed, 5.0)
                    submit.assert_not_called()
                    release.set()
                    service.join(2)
                    self.assertFalse(service.is_alive())
                    self.assertEqual(manager._active_cloud_requests, {})
                    self.assertEqual(manager.submit(request), "admitted")
                    submit.assert_called_once()
            finally:
                release.set()
                service.join(2)

    def test_unstarted_cloud_service_is_removed_and_worker_stopped(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"audio", filename="clip.wav")
            request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider="chatgpt",
                llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90)
            cloud = SimpleNamespace(primary=None, settings=SimpleNamespace(asr_provider="groq", asr_model="whisper"))
            state = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state["alive"]
            process.terminate.side_effect = lambda: state.update(alive=False)
            with mock.patch.object(manager._ctx, "Process", return_value=process), mock.patch(
                "app_backend.jobs.threading.Thread", side_effect=RuntimeError("thread unavailable")
            ):
                with self.assertRaisesRegex(RuntimeError, "thread unavailable"):
                    manager.submit(request, cloud_runtime=cloud)
            self.assertEqual(manager._active_cloud_requests, {})
            self.assertEqual(manager._processes, {})
            process.terminate.assert_called_once()
            job_file = next(config.jobs_dir.glob("asmt_*.json"))
            self.assertEqual(_read_json(job_file)["status"], "cancelled")

    def test_cloud_wait_budget_starts_when_active_call_is_observed(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            active = threading.Event()
            active.set()
            manager._active_cloud_requests["asmt_finishing"] = active
            request = AssessmentCreateRequest(audio_id="unused", whisper="tiny", provider="ollama",
                llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90)
            clock = {"now": 0.0}
            def finish_slow_scan():
                clock["now"] = 10.0

            with mock.patch("app_backend.jobs.time.monotonic", side_effect=lambda: clock["now"]), mock.patch.object(
                manager, "wait_for_finished_workers", side_effect=finish_slow_scan
            ), mock.patch(
                "app_backend.jobs.time.sleep", side_effect=lambda _seconds: active.clear()
            ), mock.patch.object(manager, "_submit", return_value="admitted") as submit:
                self.assertEqual(manager.submit(request), "admitted")
            submit.assert_called_once()

    def test_status_warning_deadline_uses_configured_model_timeout_and_cloud_phase(self):
        from app_core.openrouter_cloud import (FREE_TUTOR_TOTAL_DEADLINE_SEC, PAID_TUTOR_TOTAL_DEADLINE_SEC,
                                               OPENROUTER_PREFLIGHT_TIMEOUT_SEC)
        self.assertEqual(CLOUD_LLM_RESPONSE_TIMEOUT_SEC,
                         FREE_TUTOR_TOTAL_DEADLINE_SEC + PAID_TUTOR_TOTAL_DEADLINE_SEC +
                         4 * OPENROUTER_PREFLIGHT_TIMEOUT_SEC + QUIET_WARNING_MARGIN_SEC)
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            job_file = config.jobs_dir / "asmt_deadline.json"
            job_file.write_text(json.dumps({"assessment_id": "asmt_deadline", "status": "running",
                "phase": "scoring_rubric", "request": {"cloud_broker": False}}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"LLM_TIMEOUT_SEC": "240.5"}):
                self.assertEqual(manager.get_status("asmt_deadline").quiet_warning_after_sec, 241 + QUIET_WARNING_MARGIN_SEC)
            job_file.write_text(json.dumps({"assessment_id": "asmt_deadline", "status": "running",
                "phase": "scoring_rubric", "request": {"cloud_broker": False, "provider": "openrouter",
                    "llm_model": "vendor/paid"}}), encoding="utf-8")
            self.assertEqual(manager.get_status("asmt_deadline").quiet_warning_after_sec,
                             PAID_TUTOR_TOTAL_DEADLINE_SEC + QUIET_WARNING_MARGIN_SEC)
            job_file.write_text(json.dumps({"assessment_id": "asmt_deadline", "status": "running",
                "phase": "scoring_rubric", "request": {"cloud_broker": True, "provider": "openrouter",
                    "llm_model": "vendor/free:free"}}), encoding="utf-8")
            self.assertEqual(manager.get_status("asmt_deadline").quiet_warning_after_sec,
                             CLOUD_LLM_RESPONSE_TIMEOUT_SEC + QUIET_WARNING_MARGIN_SEC)
            job_file.write_text(json.dumps({"assessment_id": "asmt_deadline", "status": "running",
                "phase": "transcribing", "request": {"cloud_broker": False}}), encoding="utf-8")
            self.assertIsNone(manager.get_status("asmt_deadline").quiet_warning_after_sec)
            job_file.write_text(json.dumps({"assessment_id": "asmt_deadline", "status": "running",
                "phase": "transcribing", "request": {"cloud_broker": True, "asr_provider": "groq"}}), encoding="utf-8")
            self.assertGreaterEqual(manager.get_status("asmt_deadline").quiet_warning_after_sec, 660 + QUIET_WARNING_MARGIN_SEC)

    def test_status_timestamps_change_only_for_meaningful_transitions(self):
        with tempfile.TemporaryDirectory() as directory:
            job_file = Path(directory) / "asmt_test.json"
            job_file.write_text(json.dumps({"status": "queued", "phase": "queued", "created_at": "2026-01-01T00:00:00+00:00"}))
            with mock.patch("app_backend.jobs._now_iso", side_effect=["2026-01-01T00:00:01+00:00", "2026-01-01T00:00:02+00:00"]):
                started = _update_job_file(job_file, status="running", phase="transcribing")
                repeated = _update_job_file(job_file, status="running", phase="transcribing")
                scoring = _update_job_file(job_file, status="running", phase="scoring_rubric")
            self.assertEqual(started["updated_at"], "2026-01-01T00:00:01+00:00")
            self.assertEqual(repeated["updated_at"], started["updated_at"])
            self.assertEqual(scoring["phase_started_at"], "2026-01-01T00:00:02+00:00")

    def test_job_status_stays_readable_while_a_new_status_is_staged(self):
        with tempfile.TemporaryDirectory() as directory:
            job_file = Path(directory) / "asmt_staged.json"
            old = {"assessment_id": "asmt_staged", "status": "running", "phase": "transcribing"}
            new = {"assessment_id": "asmt_staged", "status": "completed", "phase": "done", "payload": {"report": "x" * 100_000}}
            _write_json(job_file, old)
            replace = os.replace

            def inspect_before_replace(source, destination):
                self.assertEqual(destination, job_file)
                self.assertEqual(_read_json(job_file), old)
                self.assertEqual(json.loads(Path(source).read_text(encoding="utf-8")), new)
                replace(source, destination)

            with mock.patch("app_backend.jobs.os.replace", side_effect=inspect_before_replace):
                _write_json(job_file, new)
            self.assertEqual(_read_json(job_file), new)
            self.assertEqual(list(Path(directory).iterdir()), [job_file])

            with mock.patch("app_backend.jobs.os.replace", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    _write_json(job_file, old)
            self.assertEqual(_read_json(job_file), new)
            self.assertEqual(list(Path(directory).iterdir()), [job_file])

    def test_prunable_job_metadata_files_handles_mixed_case_terminal_statuses(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8766)
            now = datetime(2026, 4, 22, 10, 0, tzinfo=UTC)
            old_completed = config.jobs_dir / "old-completed.json"
            old_completed.write_text(
                json.dumps({"status": "Completed", "completed_at": (now - timedelta(days=31)).isoformat()}),
                encoding="utf-8",
            )

            candidates = prunable_job_metadata_files(config.jobs_dir, now=now)

        self.assertEqual(candidates, [old_completed])

    def test_cancel_does_not_overwrite_completed_job_after_process_join(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            assessment_id = "asmt_race"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(
                json.dumps(
                    {
                        "assessment_id": assessment_id,
                        "status": "running",
                        "phase": "running",
                        "progress": 0.5,
                    }
                ),
                encoding="utf-8",
            )
            process = mock.Mock()
            process.is_alive.return_value = True

            def complete_on_join(timeout=None):
                job_file.write_text(
                    json.dumps(
                        {
                            "assessment_id": assessment_id,
                            "status": "completed",
                            "phase": "done",
                            "progress": 1.0,
                        }
                    ),
                    encoding="utf-8",
                )

            process.join.side_effect = complete_on_join
            manager._processes[assessment_id] = process

            status = manager.cancel(assessment_id)

        self.assertEqual(status.status.value, "completed")

    def test_cancel_keeps_stubborn_worker_tracked_and_blocks_submission(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            assessment_id = "asmt_stubborn"
            (config.jobs_dir / f"{assessment_id}.json").write_text(json.dumps({
                "assessment_id": assessment_id, "status": "running", "phase": "scoring_rubric", "progress": 0.5,
            }), encoding="utf-8")
            process = mock.Mock()
            process.is_alive.return_value = True
            manager._processes[assessment_id] = process
            with self.assertRaises(AssessmentBusyError):
                manager.cancel(assessment_id)
            process.terminate.assert_called_once()
            process.kill.assert_called_once()
            self.assertIs(manager._processes[assessment_id], process)
            running_status = manager.get_status(assessment_id)
            self.assertEqual(running_status.status, JobStatus.RUNNING)
            self.assertIsNotNone(running_status.worker_seen_at)
            with self.assertRaises(AssessmentBusyError):
                manager.submit(AssessmentCreateRequest(audio_id="unused", whisper="tiny", provider="ollama",
                    llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                    task_family="generic", theme="test", target_duration_sec=90))

    def test_cancel_accepts_process_exit_during_terminate_or_kill(self):
        for signal_name in ("terminate", "kill"):
            with self.subTest(signal_name=signal_name), tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
                config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
                manager = JobManager(config)
                assessment_id = f"asmt_exit_{signal_name}"
                _write_json(config.jobs_dir / f"{assessment_id}.json", {
                    "assessment_id": assessment_id, "status": "running", "phase": "scoring_rubric",
                })
                state = {"alive": True}
                process = mock.Mock()
                process.is_alive.side_effect = lambda: state["alive"]

                def exit_during_signal():
                    state["alive"] = False
                    raise ProcessLookupError("already exited")

                if signal_name == "terminate":
                    process.terminate.side_effect = exit_during_signal
                else:
                    process.kill.side_effect = exit_during_signal
                manager._processes[assessment_id] = process
                status = manager.cancel(assessment_id)
                self.assertEqual(status.status, JobStatus.CANCELLED)
                self.assertEqual(status.last_phase, "scoring_rubric")
                self.assertNotIn(assessment_id, manager._processes)

    def test_provider_request_must_finish_before_a_cancelled_job_can_be_retried(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            assessment_id = "asmt_cloud"
            (config.jobs_dir / f"{assessment_id}.json").write_text(json.dumps({
                "assessment_id": assessment_id, "status": "running", "phase": "scoring_rubric", "progress": 0.5,
            }), encoding="utf-8")
            state = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state["alive"]
            process.terminate.side_effect = lambda: state.update(alive=False)
            manager._processes[assessment_id] = process
            active = threading.Event()
            active.set()
            manager._active_cloud_requests[assessment_id] = active
            self.assertEqual(manager.cancel(assessment_id).status, JobStatus.CANCELLED)
            with self.assertRaisesRegex(AssessmentBusyError, "provider request is still finishing"):
                manager.submit(AssessmentCreateRequest(audio_id="unused", whisper="tiny", provider="ollama",
                    llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                    task_family="generic", theme="test", target_duration_sec=90))
            active.clear()
            with mock.patch.object(manager, "_submit", side_effect=ValueError("admitted")):
                with self.assertRaisesRegex(ValueError, "admitted"):
                    manager.submit(AssessmentCreateRequest(audio_id="unused", whisper="tiny", provider="ollama",
                        llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                        task_family="generic", theme="test", target_duration_sec=90))

    def test_cancel_waits_for_submit_to_register_worker(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"audio", filename="clip.wav")
            started = threading.Event()
            release = threading.Event()
            cancel_attempted = threading.Event()
            state = {"alive": True}
            process = mock.Mock()
            process.is_alive.side_effect = lambda: state["alive"]
            process.start.side_effect = lambda: (started.set(), release.wait(2))
            process.terminate.side_effect = lambda: state.update(alive=False)
            request = AssessmentCreateRequest(audio_id=upload.audio_id, whisper="tiny", provider="ollama",
                llm_model="test", expected_language="en", feedback_language="en", speaker_id="test",
                task_family="generic", theme="test", target_duration_sec=90)
            created = []
            cancelled = []
            with mock.patch.object(manager._ctx, "Process", return_value=process):
                submit_thread = threading.Thread(target=lambda: created.append(manager.submit(request)))
                submit_thread.start()
                self.assertTrue(started.wait(2))
                job_file = next(config.jobs_dir.glob("asmt_*.json"))
                cancel_thread = threading.Thread(target=lambda: (cancel_attempted.set(), cancelled.append(manager.cancel(job_file.stem))))
                cancel_thread.start()
                self.assertTrue(cancel_attempted.wait(2))
                self.assertEqual(json.loads(job_file.read_text())["status"], "queued")
                release.set()
                submit_thread.join(2)
                cancel_thread.join(2)
            self.assertFalse(submit_thread.is_alive())
            self.assertFalse(cancel_thread.is_alive())
            self.assertEqual(created[0].assessment_id, job_file.stem)
            self.assertEqual(cancelled[0].status, JobStatus.CANCELLED)
            self.assertEqual(cancelled[0].last_phase, "queued")
            self.assertEqual(json.loads(job_file.read_text())["status"], "cancelled")

    def test_recovered_job_reports_terminal_update_timestamps(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8767)
            assessment_id = "asmt_recovered"
            (config.jobs_dir / f"{assessment_id}.json").write_text(json.dumps({
                "assessment_id": assessment_id, "status": "running", "phase": "transcribing",
                "created_at": "2026-01-01T00:00:00+00:00", "updated_at": "2026-01-01T00:00:01+00:00",
            }), encoding="utf-8")
            manager = JobManager(config)
            status = manager.get_status(assessment_id)
            self.assertEqual(status.status, JobStatus.FAILED)
            self.assertEqual(status.last_phase, "transcribing")
            self.assertEqual(status.updated_at, status.phase_started_at)
            self.assertNotEqual(status.updated_at, status.created_at)
            from fastapi.testclient import TestClient
            from app_backend.app import create_app
            response = TestClient(create_app(config)).get(f"/v1/assessments/{assessment_id}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["created_at"], status.created_at)
            self.assertEqual(response.json()["updated_at"], status.updated_at)
            self.assertEqual(response.json()["phase_started_at"], status.phase_started_at)

    def test_failed_worker_start_allows_retry_with_same_request_id(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8769)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"fake-audio", filename="sample.wav")
            request = AssessmentCreateRequest(
                audio_id=upload.audio_id, request_id="retry-start", whisper="tiny",
                provider="ollama", llm_model="demo-model", expected_language="it",
                feedback_language="en", speaker_id="speaker", task_family="free_monologue",
                theme="Travel", target_duration_sec=90,
            )
            failed = mock.Mock()
            failed.start.side_effect = OSError("spawn failed")
            retried = mock.Mock()
            with mock.patch.object(manager._ctx, "Process", side_effect=[failed, retried]):
                with self.assertRaisesRegex(OSError, "spawn failed"):
                    manager.submit(request)
                self.assertEqual(list(config.jobs_dir.glob("*.json")), [])
                created = manager.submit(request)
            retried.start.assert_called_once_with()
            self.assertIs(manager._processes[created.assessment_id], retried)
            self.assertTrue(manager._resolve_audio_path(upload.audio_id).exists())

    def test_submit_does_not_persist_llm_api_key_in_job_metadata(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8769)
            manager = JobManager(config)
            upload = manager.register_upload(data=b"fake-audio", filename="sample.wav")
            process = mock.Mock()

            with mock.patch.object(manager._ctx, "Process", return_value=process) as process_factory:
                created = manager.submit(
                    AssessmentCreateRequest(
                        audio_id=upload.audio_id,
                        whisper="tiny",
                        provider="openrouter",
                        llm_model="demo-model",
                        expected_language="it",
                        feedback_language="en",
                        speaker_id="speaker",
                        task_family="free_monologue",
                        theme="Travel",
                        target_duration_sec=90,
                        llm_api_key="sk-secret",
                    )
                )

            job_payload = json.loads((config.jobs_dir / f"{created.assessment_id}.json").read_text(encoding="utf-8"))
            self.assertNotIn("llm_api_key", job_payload["request"])
            worker_request = process_factory.call_args.kwargs["args"][1]
            self.assertEqual(worker_request["llm_api_key"], "sk-secret")
            process.start.assert_called_once_with()

    def test_worker_persists_completed_payload_summary_and_runtime_env(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8770)
            assessment_id = "asmt_worker_success"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(
                json.dumps({"assessment_id": assessment_id, "status": "queued", "phase": "queued", "progress": 0.0}),
                encoding="utf-8",
            )
            audio_path = config.app_data.uploads_dir / "sample.wav"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_path.write_bytes(b"fake-audio")
            report_path = config.app_data.reports_dir / "report.json"
            saved_payload = {
                "report": {
                    "scores": {"final": 4.2, "band": "B2"},
                    "metrics": {"duration_sec": 31},
                    "checks": {"min_words_pass": True, "language_pass": True, "content_validity_pass": True},
                    "coaching": {"next_focus": "Use clearer connectors."},
                }
            }
            request_payload = {
                "whisper": "small",
                "provider": "openrouter",
                "llm_model": "demo-model",
                "target_cefr": "B2",
                "theme": "travel",
                "task_family": "free_monologue",
                "speaker_id": "speaker",
                "target_duration_sec": 90,
                "expected_language": "it",
                "language_profile_key": "it",
                "feedback_language": "en",
                "llm_base_url": "https://openrouter.ai/api/v1",
                "dry_run": True,
                "log_dir": str(config.app_data.reports_dir),
                "label": "trial",
                "notes": "notes",
                "llm_api_key": "sk-worker",
                "openrouter_http_referer": "https://example.test/app",
                "openrouter_app_title": "Vostavo Desktop",
                "input_method": "record",
            }

            def fake_execute(run_request, status_callback):
                self.assertEqual(run_request.audio, audio_path)
                self.assertEqual(run_request.whisper_model, "small")
                self.assertEqual(run_request.provider, "openrouter")
                self.assertEqual(run_request.llm_timeout_sec, 180.0)
                self.assertTrue(run_request.dry_run)
                status_callback("transcribing")
                self.assertNotIn(mock.call(signal.ITIMER_REAL, LOCAL_ASR_TIMEOUT_SEC), asr_timer.call_args_list)
                run_request.on_local_asr_ready()
                run_request.on_local_asr_complete()
                self.assertEqual(asr_timer.call_args, mock.call(signal.ITIMER_REAL, 0))
                return AssessmentRunResult(
                    meta={},
                    output={"report": {}},
                    stdout_json="{}",
                    report=saved_payload["report"],
                    report_path=report_path,
                    saved_payload=saved_payload,
                )

            with mock.patch("app_backend.jobs.validate_audio_duration", return_value=300), mock.patch.dict("app_backend.jobs.os.environ", {}, clear=True), mock.patch("app_backend.jobs.signal.setitimer") as asr_timer, mock.patch(
                "app_backend.jobs.execute_assessment_run",
                side_effect=fake_execute,
            ):
                _job_worker(str(job_file), request_payload, str(audio_path))

                self.assertIn(mock.call(signal.ITIMER_REAL, LOCAL_ASR_TIMEOUT_SEC), asr_timer.call_args_list)
                self.assertEqual(asr_timer.call_args, mock.call(signal.ITIMER_REAL, 0))

                self.assertEqual(os.environ["LLM_API_KEY"], "sk-worker")
                self.assertEqual(os.environ["OPENROUTER_API_KEY"], "sk-worker")
                self.assertEqual(os.environ["OPENROUTER_HTTP_REFERER"], "https://example.test/app")
                self.assertEqual(os.environ["OPENROUTER_APP_TITLE"], "Vostavo Desktop")

            payload = json.loads(job_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], JobStatus.COMPLETED.value)
            self.assertEqual(payload["phase"], "done")
            self.assertEqual(payload["progress"], 1.0)
            self.assertEqual(payload["payload"], saved_payload)
            self.assertEqual(payload["summary"]["score_overall"], 4.2)
            self.assertEqual(payload["summary"]["band"], "B2")
            self.assertEqual(payload["summary"]["next_focus"], "Use clearer connectors.")
            self.assertEqual(payload["report_path"], str(report_path.resolve()))

    def test_nineteen_minute_upload_gets_scaled_asr_deadline_after_model_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            job_file = root / "upload.json"
            _write_json(job_file, {"assessment_id": "upload", "status": "queued"})
            request_payload = {"input_method": "upload", "whisper": "large-v3-turbo", "provider": "ollama",
                               "theme": "test", "task_family": "generic", "speaker_id": "test",
                               "target_duration_sec": 90, "log_dir": str(root)}

            def fake_execute(run_request, status_callback):
                status_callback("transcribing")
                self.assertFalse(any(call.args[1] > 0 for call in asr_timer.call_args_list))
                run_request.on_local_asr_ready()
                self.assertIn(mock.call(signal.ITIMER_REAL, 57 * 60), asr_timer.call_args_list)
                return AssessmentRunResult(meta={}, output={}, stdout_json="{}", report={}, report_path=None, saved_payload={})

            with mock.patch("app_backend.jobs.validate_audio_duration", return_value=19 * 60), mock.patch(
                "app_backend.jobs.signal.setitimer"
            ) as asr_timer, mock.patch("app_backend.jobs.execute_assessment_run", side_effect=fake_execute):
                _job_worker(str(job_file), request_payload, str(root / "long-upload.wav"))
            self.assertEqual(_read_json(job_file)["status"], "completed")

    def test_worker_environment_llm_timeout_overrides_practice_default(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8770)
            job_file = config.jobs_dir / "asmt_timeout_override.json"
            job_file.write_text(json.dumps({"status": "queued"}), encoding="utf-8")
            request_payload = {
                "whisper": "small",
                "provider": "ollama",
                "theme": "travel",
                "task_family": "free_monologue",
                "speaker_id": "speaker",
                "target_duration_sec": 90,
                "log_dir": str(config.app_data.reports_dir),
            }
            with mock.patch.dict("app_backend.jobs.os.environ", {"LLM_TIMEOUT_SEC": "42.5"}, clear=True), mock.patch(
                "app_backend.jobs.validate_audio_duration"
            ), mock.patch("app_backend.jobs.execute_assessment_run", side_effect=RuntimeError("stop after capture")) as execute:
                _job_worker(str(job_file), request_payload, str(config.app_data.uploads_dir / "sample.wav"))

            self.assertEqual(execute.call_args.args[0].llm_timeout_sec, 42.5)

    def test_worker_persists_local_provider_failure_code(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8771)
            assessment_id = "asmt_worker_failure"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(
                json.dumps({"assessment_id": assessment_id, "status": "queued", "phase": "queued", "progress": 0.0}),
                encoding="utf-8",
            )
            audio_path = config.app_data.uploads_dir / "sample.wav"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_path.write_bytes(b"fake-audio")
            request_payload = {
                "whisper": "small",
                "provider": "ollama",
                "llm_model": "demo-model",
                "theme": "travel",
                "task_family": "free_monologue",
                "speaker_id": "speaker",
                "target_duration_sec": 90,
                "log_dir": str(config.app_data.reports_dir),
            }

            with mock.patch("app_backend.jobs.validate_audio_duration"), mock.patch(
                "app_backend.jobs.execute_assessment_run",
                side_effect=RuntimeError("connection refused by local provider"),
            ):
                _job_worker(str(job_file), request_payload, str(audio_path))

            payload = json.loads(job_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], JobStatus.FAILED.value)
            self.assertEqual(payload["phase"], "failed")
            self.assertEqual(payload["progress"], 1.0)
            self.assertEqual(payload["error"]["code"], ErrorCode.LOCAL_PROVIDER_NOT_RUNNING.value)
            self.assertIn("connection refused", payload["error"]["detail"])

    def test_worker_reports_short_recording_without_creating_a_review(self):
        from assessment_runtime.recording_policy import RecordingTooShortError

        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8771)
            job_file = config.jobs_dir / "asmt_short.json"
            job_file.write_text(json.dumps({"assessment_id": "asmt_short", "status": "queued"}), encoding="utf-8")
            request_payload = {"theme": "Synthetic topic", "speaker_id": "synthetic", "task_family": "free_monologue",
                               "target_duration_sec": 60, "whisper": "small", "provider": "ollama",
                               "log_dir": str(config.app_data.reports_dir)}
            with mock.patch("app_backend.jobs.validate_audio_duration"), mock.patch(
                "app_backend.jobs.execute_assessment_run", side_effect=RecordingTooShortError(),
            ):
                _job_worker(str(job_file), request_payload, str(config.app_data.uploads_dir / "short.wav"))
            payload = json.loads(job_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], JobStatus.FAILED.value)
            self.assertEqual(payload["error"]["code"], ErrorCode.RECORDING_TOO_SHORT.value)
            self.assertIn("at least 30 seconds", payload["error"]["detail"])
            self.assertIsNone(payload.get("payload"))
            self.assertIsNone(payload.get("report_path"))

    def test_get_status_marks_unfinished_job_failed_when_worker_exited(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8772)
            manager = JobManager(config)
            assessment_id = "asmt_dead_worker"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(
                json.dumps({"assessment_id": assessment_id, "status": "running", "phase": "transcribing", "progress": 0.0}),
                encoding="utf-8",
            )
            process = mock.Mock()
            process.is_alive.return_value = False
            process.exitcode = 9
            manager._processes[assessment_id] = process

            status = manager.get_status(assessment_id)

        self.assertEqual(status.status, JobStatus.FAILED)
        self.assertEqual(status.phase, "failed")
        self.assertEqual(status.progress, 1.0)
        self.assertEqual(status.error.code, ErrorCode.RUNTIME)
        self.assertIn("exited unexpectedly with code 9", status.error.detail)
        process.join.assert_called_once_with(timeout=0.1)
        self.assertNotIn(assessment_id, manager._processes)

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "POSIX alarm required")
    def test_get_status_explains_local_asr_worker_timeout(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8772)
            manager = JobManager(config)
            assessment_id = "asmt_asr_timeout"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(json.dumps({"assessment_id": assessment_id, "status": "running", "phase": "transcribing"}), encoding="utf-8")
            process = mock.Mock()
            process.is_alive.return_value = False
            process.exitcode = -signal.SIGALRM
            manager._processes[assessment_id] = process

            status = manager.get_status(assessment_id)

        self.assertEqual(status.status, JobStatus.FAILED)
        self.assertIn("Speech recognition took too long", status.error.detail)
        self.assertIn("audio file is saved", status.error.detail)

    def test_cancel_marks_queued_job_cancelled_without_worker_process(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8773)
            manager = JobManager(config)
            assessment_id = "asmt_cancel_queued"
            job_file = config.jobs_dir / f"{assessment_id}.json"
            job_file.write_text(
                json.dumps({"assessment_id": assessment_id, "status": "queued", "phase": "queued", "progress": 0.0}),
                encoding="utf-8",
            )

            status = manager.cancel(assessment_id)

        self.assertEqual(status.status, JobStatus.CANCELLED)
        self.assertEqual(status.phase, "cancelled")
        self.assertEqual(status.progress, 1.0)
        self.assertEqual(status.error.code, ErrorCode.CANCELLATION)

    def test_shutdown_logs_worker_termination_failures(self):
        with tempfile.TemporaryDirectory() as app_dir, tempfile.TemporaryDirectory() as cache_dir:
            config = build_backend_runtime_config(app_data_dir=app_dir, cache_dir=cache_dir, port=8768)
            manager = JobManager(config)
            process = mock.Mock()
            process.pid = 12345
            process.is_alive.return_value = True
            manager._processes["asmt_stuck"] = process

            with mock.patch("app_backend.jobs.os.kill", side_effect=OSError("denied")), self.assertLogs(
                "app_backend.jobs",
                level="WARNING",
            ) as logs:
                manager.shutdown()

        self.assertIn("Could not terminate assessment worker", "\n".join(logs.output))
        process.join.assert_called_once_with(timeout=0.5)
        self.assertNotIn("asmt_stuck", manager._processes)


if __name__ == "__main__":
    unittest.main()


def test_completed_worker_teardown_is_drained_before_a_following_submission(tmp_path):
    config = build_backend_runtime_config(app_data_dir=tmp_path / 'app', cache_dir=tmp_path / 'cache', port=8765)
    manager = JobManager(config)
    process = mock.Mock()
    process.is_alive.return_value = True
    manager._processes['asmt_completed'] = process
    (config.jobs_dir / 'asmt_completed.json').write_text(json.dumps({'assessment_id': 'asmt_completed', 'status': 'completed'}))
    process.join.side_effect = lambda timeout: setattr(process.is_alive, 'return_value', False)
    request = AssessmentCreateRequest(audio_id='aud_fixture', whisper='tiny', provider='ollama', llm_model='fixture', expected_language='en', feedback_language='en', speaker_id='fixture', task_family='free_monologue', theme='travel', target_duration_sec=90)
    with mock.patch.object(manager, '_submit', return_value='accepted'):
        assert manager.submit(request) == 'accepted'
    process.join.assert_any_call(timeout=1.0)
    assert 'asmt_completed' not in manager._processes


def test_active_worker_is_not_joined_or_cancelled_to_admit_a_second_submission(tmp_path):
    import pytest
    from app_backend.jobs import AssessmentBusyError
    config = build_backend_runtime_config(app_data_dir=tmp_path / 'app', cache_dir=tmp_path / 'cache', port=8765)
    manager = JobManager(config)
    process = mock.Mock()
    process.is_alive.return_value = True
    manager._processes['asmt_active'] = process
    (config.jobs_dir / 'asmt_active.json').write_text(json.dumps({'status': 'running'}))
    with pytest.raises(AssessmentBusyError):
        manager.submit(AssessmentCreateRequest(audio_id='aud_fixture', whisper='tiny', provider='ollama', llm_model='fixture', expected_language='en', feedback_language='en', speaker_id='fixture', task_family='free_monologue', theme='travel', target_duration_sec=90))
    process.join.assert_not_called()
    process.terminate.assert_not_called()
