# Synthetic Tutor feedback release gate

This is the synthetic-only corpus, head-to-head harness, blind two-judge rubric,
and scorer from the 2026-12-13 feedback investigation. No learner recordings or
personal data are included. `corpus_synthetic.json` contains eight cases, 47
planted spoken errors, answer keys and known ASR traps. The synthetic
`asr_words` supply word confidences, including one deliberately low-confidence
error word, so the real cloud validation path is exercised.

The `vostavo:tutor:*` arm calls `assessment_runtime.llm_client.generate_tutor`
and `assessment_runtime.tutor.tutor_prompt`. It passes the corpus transcript and
`asr_words`, and uses the same OpenRouter JSON mode and local schema validation as an
assessment job. CLI-backed Claude runs patch only the transport, keeping the
cloud validation path. The default arm is Gemini 3.8 Flash via OpenRouter.
The two selectable Tutor cloud models force local ASR in the product sharing
route and job snapshot, even if an older Groq speech setting is saved. Only
the transcript and task context go to OpenRouter. Tutor requests allow up to
8,192 output tokens so the complete error inventory is not cut off.

Run the gate from the repository root, with the owner's existing OpenRouter
connection and logged-in Claude/Codex CLIs. Keep all generated data outside
the repository. Example:

```sh
mkdir -p /tmp/vostavo-tutor-gate/runs
PY=.venv/bin/python
CORPUS=benchmarks/feedback_quality/corpus_synthetic.json
$PY -I benchmarks/feedback_quality/harness.py vostavo:tutor:openrouter:google/gemini-3.8-flash /tmp/vostavo-tutor-gate/runs/default.jsonl "$CORPUS" --runs 3
$PY -I benchmarks/feedback_quality/harness.py direct:openrouter:google/gemini-3.8-flash /tmp/vostavo-tutor-gate/runs/direct.jsonl "$CORPUS" --runs 3
ARM_INCLUDE='^(vostavo:tutor|direct:)' $PY -I benchmarks/feedback_quality/judge.py claude:opus /tmp/vostavo-tutor-gate/opus.jsonl /tmp/vostavo-tutor-gate/runs "$CORPUS"
ARM_INCLUDE='^(vostavo:tutor|direct:)' $PY -I benchmarks/feedback_quality/judge.py codex:gpt-6.2-sol /tmp/vostavo-tutor-gate/gpt.jsonl /tmp/vostavo-tutor-gate/runs "$CORPUS"
$PY -I benchmarks/feedback_quality/score.py /tmp/vostavo-tutor-gate/runs "$CORPUS" --judges /tmp/vostavo-tutor-gate/opus.jsonl /tmp/vostavo-tutor-gate/gpt.jsonl
```

Retries append to the run and judge JSONL files. The latest harness attempt
wins for each arm, case and run. Each run records a fingerprint of its arm,
case inputs and effective prompt; the harness regenerates a stale latest run
when any of those change. Judge records contain a hash of the exact output
set and case material they saw; rerun both judges after a harness output
changes. The scorer ignores superseded judgments, requires two distinct
judge identities, and displays cost as unavailable when usage is incomplete.

The final scorer exits nonzero unless each synthetic case has at least three
distinct runs with both blind judges, input-error recall is at least 95%, at least 90% of found errors have
both a correct fix and rule, false claims average at most 0.3 per session,
known ASR artefacts are never blamed, and no session lacks feedback.

The local qwen mode is a separate product mode. Its model-written rules are
hidden from learners and are not an alternative to the cloud quality gate.
