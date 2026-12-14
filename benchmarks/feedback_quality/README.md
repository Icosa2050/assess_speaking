# Synthetic Tutor feedback release gate

This is the synthetic-only corpus, head-to-head harness, blind two-judge rubric,
and scorer from the 2026-12-13 feedback investigation. No learner recordings or
personal data are included. `corpus_synthetic.json` contains 12 cases, 63
planted spoken errors (60 visible in the ASR input), answer keys and known ASR
traps. The original cases include synthetic word confidences, including one
deliberately low-confidence error word. The four P3 media-kit cases retain the
local ASR word confidences, so the real cloud validation path is exercised.

The P3 cases are `it-video`, `it-control`, `en-mp4` and `en-m4a`, derived from
the synthetic 2026-12-13 P3 media kit. Its Italian video and audio control
share the planted script; only the control transcript adds the unspoken
`Grazie. Grazie.` ASR hallucination. The English MP4 and M4A share the same
planted script and ASR transcript. No media file or owner recording is stored
in this repository. The source kit's SHA-256 values are:

| Case | Source file | SHA-256 |
|---|---|---|
| `it-video` | `Italian-video.mp4` | `aba64598df229f72092c9dad43a89663a93db31cea99e32bfd0f4ae3479f55e9` |
| `it-control` | `Italian-control.m4a` | `ddec16e0b25887015cd71e4327b4b2709e3e5dcc9b5b8a96af083cdac236adbf` |
| `en-mp4` | `English-audio.mp4` | `1efc5283ef3a8d5afd796a9cdbf36f635f9efe810325548dcb9389a7c78a516b` |
| `en-m4a` | `English-control.m4a` | `b667bc14fbf7cecf25d49e0203a4f5b3c9528d202e74d98eca8834d50b6c997b` |

In both English P3 clips, the spoken error `didn't started` is rewritten by
Whisper as `didn't start it`. The answer key marks it `in_transcript: false`:
this is a known 0.2 ASR limitation, not a Tutor recall miss for 0.1.0. The
scorer still reports spoken-error recall, but the release recall threshold
uses only errors present in the input transcript. False claims and needless
edits remain counted, including any unnecessary article before `Mia sorella`.
Judge flags on cases with an ASR-hidden spoken error are reported separately
as `asr_hidden_case_blame` in the gate JSON. This known 0.2 limitation is
visible in the gate report; the 0.1.0 ASR-blame check still applies to planted
ASR traps such as the Italian control's unspoken `Grazie. Grazie.`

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

The final scorer exits nonzero unless each of the 12 synthetic cases has at least three
distinct runs with both blind judges, input-error recall is at least 95%, at least 90% of found errors have
both a correct fix and rule, false claims average at most 0.3 per session,
known ASR artefacts are never blamed, and no session lacks feedback.

The local qwen mode is a separate product mode. Its model-written rules are
hidden from learners and are not an alternative to the cloud quality gate.
