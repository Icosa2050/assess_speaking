"""Synthetic feedback benchmark through Vostavo's real Tutor generation path.

Usage: python harness.py ARM OUT.jsonl corpus_synthetic.json [--runs N] [--only id,id]
Arms: vostavo:tutor:openrouter:google/gemini-3.8-flash,
      vostavo:tutor:claude:sonnet, direct:claude:sonnet,
      direct:openrouter:google/gemini-3.8-flash
"""
from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from assessment_runtime.llm_client import generate_tutor  # noqa: E402
from assessment_runtime.tutor import tutor_prompt  # noqa: E402

LANG = {"en": "English", "it": "Italian"}


def tutor_case_prompt(case: dict) -> str:
    return tutor_prompt(case["transcript"], language=case["language"], feedback_language="en",
                        target_cefr=case["cefr"], theme=case["theme"],
                        target_duration_sec=case["target_duration_sec"])


def direct_case_prompt(case: dict) -> str:
    return (f"I'm learning {LANG[case['language']]}, level {case['cefr']}. Here is what I said in a speaking "
            f"exercise (topic: \"{case['theme']}\"). It's the automatic transcript of my recording:\n\n"
            f"{case['transcript']}\n\nGive me feedback.")


def generation_fingerprint(arm: str, case: dict) -> str:
    prompt = tutor_case_prompt(case) if arm.startswith("vostavo:tutor:") else direct_case_prompt(case)
    canonical = json.dumps({"arm": arm, "case": case, "prompt": prompt}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def claude_cli(model: str, prompt: str, timeout: int = 600):
    with tempfile.TemporaryDirectory(prefix="vostavo-bench-claude-") as empty:
        proc = subprocess.run(
            ["claude", "-p", "--model", model, "--system-prompt", "You are Claude, a helpful AI assistant.",
             "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
             "--no-session-persistence", "--output-format", "json"],
            input=prompt, capture_output=True, text=True, timeout=timeout, cwd=empty,
        )
    if proc.returncode:
        raise RuntimeError(f"Claude CLI failed ({proc.returncode}): {proc.stderr[-300:]}")
    response = json.loads(proc.stdout)
    if response.get("is_error"):
        raise RuntimeError(str(response.get("result"))[:300])
    return response["result"], {"cost": response.get("total_cost_usd")}


def codex_cli(model: str, prompt: str, timeout: int = 900):
    with tempfile.TemporaryDirectory(prefix="vostavo-bench-codex-") as empty:
        output = Path(empty) / "answer.txt"
        proc = subprocess.run(
            ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
             "-s", "read-only", "-C", empty, "-m", model, "-c", "model_reasoning_effort=medium",
             "-o", str(output), "-"],
            input=prompt, capture_output=True, text=True, timeout=timeout,
        )
        answer = output.read_text() if output.exists() else ""
    if proc.returncode or not answer.strip():
        raise RuntimeError(f"Codex CLI failed ({proc.returncode}): {proc.stderr[-300:]}")
    return answer, {}


def openrouter(model: str, prompt: str):
    from assessment_runtime.llm_client import _chat_completion
    return _chat_completion("openrouter", model, prompt, 300, os.getenv("OPENROUTER_API_KEY"),
                            require_json_object=False), {}


def chat(backend: str, model: str, prompt: str, temperature=None):
    if backend == "claude":
        return claude_cli(model, prompt)
    if backend == "codex":
        return codex_cli(model, prompt)
    if backend == "openrouter":
        return openrouter(model, prompt)
    raise ValueError(f"unsupported backend: {backend}")


def run_tutor(backend: str, model: str, case: dict):
    prompt = tutor_case_prompt(case)
    def invoke():
        return generate_tutor("openrouter", model, prompt, transcript=case["transcript"],
                              asr_words=case["asr_words"], timeout_sec=300,
                              openrouter_api_key=os.getenv("OPENROUTER_API_KEY"))
    if backend == "openrouter":
        result, raw = invoke()
        usage = {}
    else:
        import assessment_runtime.llm_client as client
        calls = []
        def completion(_provider, _model, text, *_args, **_kwargs):
            answer, usage = chat(backend, model, text)
            calls.append(usage)
            return answer
        with patch.object(client, "_chat_completion", completion):
            result, raw = invoke()
        usage = {"calls": calls}
    detail = result.to_dict()
    detail["raw"] = raw
    return json.dumps(result.to_dict(), ensure_ascii=False), detail, usage


def run_direct(backend: str, model: str, case: dict):
    prompt = direct_case_prompt(case)
    answer, usage = chat(backend, model, prompt)
    return answer, None, usage


def run(arm: str, case: dict):
    kind, route, backend, *model_parts = arm.split(":")
    model = ":".join(model_parts)
    if kind == "vostavo" and route == "tutor":
        return run_tutor(backend, model, case)
    if kind == "direct":
        return run_direct(route, ":".join([backend, *model_parts]), case)
    raise ValueError(arm)


def main():
    arm, output, corpus, *args = sys.argv[1:]
    runs, only = 3, None
    index = 0
    while index < len(args):
        if args[index] == "--runs":
            runs = int(args[index + 1]); index += 2
        elif args[index] == "--only":
            only = set(args[index + 1].split(",")); index += 2
        else:
            raise ValueError(args[index])
    cases = json.loads(Path(corpus).read_text(encoding="utf-8"))
    if only:
        cases = [case for case in cases if case["id"] in only]
    fingerprints = {case["id"]: generation_fingerprint(arm, case) for case in cases}
    done = set()
    out = Path(output)
    if out.exists():
        latest = {}
        for row in map(json.loads, out.read_text().splitlines()):
            if row.get("arm") == arm:
                latest[(row["case"], row["run"])] = row
        done = {key for key, row in latest.items()
                if row.get("generation_fingerprint") == fingerprints.get(key[0])
                and row.get("output") and not row.get("transport_error")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for repeat in range(1, runs + 1):
            for case in cases:
                if (case["id"], repeat) in done:
                    continue
                started = time.monotonic()
                row = {"arm": arm, "case": case["id"], "run": repeat, "real": False,
                       "generation_fingerprint": fingerprints[case["id"]]}
                try:
                    answer, detail, usage = run(arm, case)
                    row.update(output=answer, detail=detail, usage=usage)
                except Exception as exc:
                    row.update(output="", transport_error=f"{type(exc).__name__}: {str(exc)[:400]}")
                row["latency_s"] = round(time.monotonic() - started, 1)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, case["id"], repeat, row["latency_s"], row.get("transport_error", ""), flush=True)


if __name__ == "__main__":
    main()
