#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()

import copy
import json
import socket
import threading
import signal
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import traceback
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _utility_mode() -> None:
    if "--av-version" in sys.argv:
        import av.__main__
        with os.fdopen(os.dup(1), "w") as stream:
            original = sys.stdout
            original_argv = sys.argv
            try:
                sys.stdout = stream
                sys.argv = ["av", "--version"]
                av.__main__.main()
            finally:
                sys.argv = original_argv
                sys.stdout = original
        raise SystemExit(0)
    if "--ffmpeg-license-report" in sys.argv:
        import av
        import av._core
        payload = {"pyav_version": av.__version__, "libraries": av._core.library_meta}
        with os.fdopen(os.dup(1), "w") as stream:
            stream.write(json.dumps(payload) + "\n")
        raise SystemExit(0)
    if "--validate-audio" in sys.argv:
        from assessment_runtime.media import validate_duration
        parser = argparse.ArgumentParser()
        parser.add_argument("--validate-audio", type=Path, required=True)
        parser.add_argument("--max-seconds", type=float, required=True)
        parser.add_argument("--require-speech", action="store_true")
        parser.add_argument("--validation-result", type=Path, required=True)
        args = parser.parse_args()
        try:
            duration_sec = validate_duration(args.validate_audio, args.max_seconds, require_speech=args.require_speech)
            result = {"ok": True, "duration_sec": duration_sec}
        except (ValueError, OSError, ImportError) as exc:
            result = {"ok": False, "detail": str(exc)}
        args.validation_result.write_text(json.dumps(result), encoding="utf-8")
        raise SystemExit(0 if result["ok"] else 2)
    if "--self-test" in sys.argv:
        import importlib
        import certifi
        import onnxruntime
        import faster_whisper
        from assessment_runtime.media import pcm_blocks, write_wav, write_flac_range
        for module in ("app_backend.app", "assessment_runtime.responses_client", "assessment_runtime.asr", "assessment_runtime.groq_asr", "app_core.openrouter_cloud", "assessment_runtime.checkpoints", "keyring.backends.macOS", "uvicorn.protocols.http.h11_impl"):
            importlib.import_module(module)
        sample = PROJECT_ROOT / "samples/cefr/en/B1/travel_story.wav"
        vad = Path(faster_whisper.__file__).parent / "assets/silero_vad_v6.onnx"
        if not vad.exists():
            vad = next((Path(faster_whisper.__file__).parent / "assets").glob("*.onnx"))
        onnxruntime.InferenceSession(str(vad), providers=["CPUExecutionProvider"])
        assert Path(certifi.where()).is_file()
        import tempfile
        import av
        with tempfile.TemporaryDirectory(prefix="vostavo-self-test-") as folder:
            source = Path(folder) / "sample.wav"
            encoded = Path(folder) / "sample.flac"
            write_wav(sample, source)
            write_flac_range(source, encoded, 0, 1)
            with av.open(str(encoded)) as audio:
                assert sum(frame.samples for frame in audio.decode(audio=0)) == 16000
        # Fixed, offline self-test only: no account store, listener or endpoint override.
        # Exercise the compiled broker/adapters with the same provider URLs as production.
        from types import SimpleNamespace
        import httpx
        from app_backend.cloud_runtime import CloudRuntime
        from app_core.cloud_policy import CloudSettings, write_settings
        from app_core.state import AppPreferences, ProviderConnection
        original_client = httpx.Client
        def fixture(request):
            if request.url == "https://api.groq.com/openai/v1/audio/transcriptions":
                assert b"fLaC" in request.content
                return httpx.Response(200, json={"text": "I I think", "language": "english", "words": [
                    {"word": "I", "start": .1, "end": .3}, {"word": "I", "start": .4, "end": .6},
                    {"word": "think", "start": .7, "end": .9}]})
            if request.url == "https://openrouter.ai/api/v1/models":
                return httpx.Response(200, json={"data": [{"id": "fixture/model:free", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": ["response_format"]}]})
            assert request.url == "https://openrouter.ai/api/v1/chat/completions"
            body = json.loads(request.content)
            assert body["provider"]["max_price"]["prompt"] == 0
            assert body["provider"]["allow_fallbacks"] is False
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})
        class FixtureClient(original_client):
            def __init__(self, **kwargs):
                super().__init__(transport=httpx.MockTransport(fixture), trust_env=False, **kwargs)
        with tempfile.TemporaryDirectory(prefix="vostavo-cloud-self-test-") as folder:
            root = Path(folder)
            speech = ProviderConnection(connection_id="speech", provider_kind="groq", secret_ref="fixture")
            analysis = ProviderConnection(connection_id="analysis", provider_kind="openrouter", default_model="fixture/model:free", secret_ref="fixture")
            state = SimpleNamespace(prefs=AppPreferences(connections=[speech, analysis], active_connection_id="analysis"))
            write_settings(root, CloudSettings(asr_provider="groq", asr_connection_id="speech", openrouter_modes={"analysis": "free"}))
            runtime = CloudRuntime(root, state, lambda _: "fixture-only", audio_path=sample, cache_root=root / "stages")
            httpx.Client = FixtureClient
            try:
                transcript = runtime.handle({"operation": "asr"})
                assert transcript["text"] == "I I think" and len(transcript["words"]) == 3
                reply = runtime.handle({"operation": "completion", "provider": "openrouter", "model": "fixture/model:free", "prompt": "fixed self-test", "timeout": 2, "schema": {"name": "selftest", "schema": {"type": "object"}}})
                assert json.loads(reply["text"])["ok"] is True
            finally:
                httpx.Client = original_client
        result = json.dumps({"ok": True, "frozen": bool(getattr(sys, "frozen", False)), "sample_bytes": sum(map(len, pcm_blocks(sample))), "vad": True, "certificates": True, "cloud_flac": True, "cloud_modules": True, "cloud_broker_fixture": True})
        # PyInstaller windowed mode sets sys.stdout=None; preserve redirected fd.
        with os.fdopen(os.dup(1), "w") as output:
            output.write(result + "\n")
        raise SystemExit(0)


if __name__ == "__main__":
    _utility_mode()

from app_backend.app import create_app
from app_backend.config import (
    BACKEND_LOG_BACKUP_COUNT,
    BACKEND_LOG_MAX_BYTES,
    build_backend_runtime_config,
    resolve_backend_log_file,
)
from app_backend.contracts import CleanupTarget
from app_backend.maintenance import execute_cleanup
from app_core.app_data import APP_CACHE_HOME_ENV_VAR, APP_DATA_HOME_ENV_VAR


def _log_uncaught_thread(args: threading.ExceptHookArgs) -> None:
    if issubclass(args.exc_type, SystemExit):
        return
    # Keep useful call sites without writing exception values or source lines,
    # which can contain provider secrets or learner content.
    frames: list[str] = []
    traceback_frame = args.exc_traceback
    while traceback_frame is not None:
        frame = traceback_frame.tb_frame
        frames.append(f"{Path(frame.f_code.co_filename).name}:{traceback_frame.tb_lineno}:{frame.f_code.co_name}")
        traceback_frame = traceback_frame.tb_next
    logging.getLogger("vostavo.backend").error(
        "Uncaught thread exception: %s at %s",
        args.exc_type.__name__,
        " > ".join(frames[-6:]) or "unknown location",
    )


class _BackendLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        safe_record = copy.copy(record)
        if isinstance(record.msg, BaseException):
            safe_record.msg = type(record.msg).__name__
        if isinstance(record.args, tuple):
            safe_record.args = tuple(type(arg).__name__ if isinstance(arg, BaseException) else arg for arg in record.args)
        elif isinstance(record.args, dict):
            safe_record.args = {key: type(arg).__name__ if isinstance(arg, BaseException) else arg for key, arg in record.args.items()}
        safe_record.exc_info = None
        safe_record.exc_text = None
        safe_record.stack_info = None
        rendered = super().format(safe_record)
        if record.exc_info and record.exc_info[0] is not None:
            rendered += f" exception_type={record.exc_info[0].__name__}"
            if isinstance(record.exc_info[1], FileNotFoundError):
                exception = record.exc_info[1]
                frames = traceback.extract_tb(record.exc_info[2])
                operation = next((frame.name for frame in reversed(frames) if frame.name not in {"__call__", "run_asgi"}), "unknown")
                filename = exception.filename
                if filename:
                    path = Path(filename)
                    try:
                        path = Path("~") / path.relative_to(Path.home())
                    except ValueError:
                        pass
                    safe_path = str(path).replace("\n", "?").replace("\r", "?")
                else:
                    safe_path = "unknown"
                rendered += f" operation={operation} path={safe_path}"
        return rendered


def _configure_backend_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_file,
        maxBytes=BACKEND_LOG_MAX_BYTES,
        backupCount=BACKEND_LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setFormatter(_BackendLogFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

    for logger_name, level in (
        ("uvicorn", logging.INFO),
        ("uvicorn.error", logging.INFO),
        ("uvicorn.access", logging.INFO),
        ("vostavo.backend", logging.INFO),
        ("app_backend.whisper_downloads", logging.INFO),
        ("app_backend.jobs", logging.INFO),
        ("app_backend", logging.WARNING),
        ("app_core", logging.WARNING),
        ("app_core.diagnostics", logging.INFO),
        ("assessment_runtime", logging.WARNING),
    ):
        logger = logging.getLogger(logger_name)
        logger.handlers = [handler]
        logger.setLevel(level)
        logger.propagate = False
    threading.excepthook = _log_uncaught_thread


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Vostavo local backend.")
    parser.add_argument("--app-data-dir", default="", help="Override the local app-data root.")
    parser.add_argument("--cache-dir", default="", help="Override the local cache root.")
    parser.add_argument("--log-dir", default="", help="Override the reports/history directory.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to.")
    parser.add_argument("--port", type=int, required=True, help="Port to bind to; 0 allocates atomically.")
    parser.add_argument("--desktop-owned", action="store_true")
    parser.add_argument("--ready-file", type=Path)
    return parser.parse_args(argv)


def _run_startup_cleanup(config) -> None:
    execute_cleanup(config, CleanupTarget.ALL_SAFE, dry_run=False)


def main(argv: list[str] | None = None) -> int:
    if os.environ.get('VOSTAVO_FIXTURE_GUARD_LOG'):
        import webbrowser
        if not getattr(webbrowser.open, '__vostavo_fixture_guard__', False):
            raise RuntimeError('Fixture isolation is missing; backend was not started')
    args = _parse_args(argv)
    if args.app_data_dir:
        os.environ[APP_DATA_HOME_ENV_VAR] = args.app_data_dir
    if args.cache_dir:
        os.environ[APP_CACHE_HOME_ENV_VAR] = args.cache_dir
    if getattr(sys, "frozen", False) and not args.desktop_owned:
        raise RuntimeError("Packaged backend requires its desktop owner.")
    owner_input = None
    if args.desktop_owned:
        owner_input = os.fdopen(os.dup(0), "r")
        token = owner_input.readline().strip()
        media_token = owner_input.readline().strip()
        if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value) for value in (token, media_token)):
            raise RuntimeError("Desktop session token is required.")
        os.environ["VOSTAVO_SESSION_TOKEN"] = token
        os.environ["VOSTAVO_MEDIA_TOKEN"] = media_token
        os.environ["VOSTAVO_LAUNCH_MODE"] = "packaged" if getattr(sys, "frozen", False) else "repo"
        os.environ["VOSTAVO_DEPLOYMENT_MODE"] = "local"
        os.environ["VOSTAVO_AUTH_MODE"] = "guest"
    if getattr(sys, "frozen", False):
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    _configure_backend_logging(resolve_backend_log_file(args.log_dir or None))
    bound_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bound_socket.bind((args.host, args.port))
    bound_socket.listen(128)
    config = build_backend_runtime_config(
        log_dir=args.log_dir or None,
        app_data_dir=args.app_data_dir or None,
        cache_dir=args.cache_dir or None,
        port=bound_socket.getsockname()[1],
        host=args.host,
    )
    _run_startup_cleanup(config)
    logging.getLogger("vostavo.backend").info("Backend starting, frozen=%s", bool(getattr(sys, "frozen", False)))
    server = uvicorn.Server(uvicorn.Config(create_app(config), host=config.host, port=config.port, log_level="warning", log_config=None, access_log=False))
    # Uvicorn replays SIGTERM to the original handler after graceful shutdown.
    # The default handler would kill Python before our readiness cleanup runs.
    def request_shutdown(_signal=None, _frame=None):
        server.should_exit = True
    signal.signal(signal.SIGTERM, request_shutdown)
    if args.ready_file:
        pending = args.ready_file.with_suffix(".pending")
        pending.write_text(json.dumps({"port": config.port, "pid": os.getpid()}), encoding="utf-8")
        pending.replace(args.ready_file)
    if owner_input is not None:
        def watch_owner():
            owner_input.read()
            request_shutdown()
        threading.Thread(target=watch_owner, daemon=True).start()
    try:
        server.run(sockets=[bound_socket])
    finally:
        logging.getLogger("vostavo.backend").info("Backend stopped")
        bound_socket.close()
        if args.ready_file:
            args.ready_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
