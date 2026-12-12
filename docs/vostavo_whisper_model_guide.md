# Vostavo local speech model

Vostavo uses **faster-whisper `large-v3-turbo`** for all local speech recognition. There is no local model choice. Groq cloud transcription has its own `whisper-large-v3` and `whisper-large-v3-turbo` choices and is separate from this local setup.

## First run

Setup shows **Download speech model (1.6 GB)** when the model is not cached. The download runs in the background with byte progress, checks free space on the cache volume before transferring model files, and can be retried after failure. Vostavo downloads and loads the model from its own `whisper_cache_dir` (`~/Library/Caches/Vostavo/whisper` by default on macOS), without using the user's global Hugging Face cache. Retry reuses completed model files; an interrupted file restarts from the beginning in 0.1.0. Byte-level resume is a follow-up. After the one-time download, local transcription runs offline. Keep at least about 2.2 GB free for the download and a working margin.

Each assessment runs in a separate worker process. It loads turbo once for that recording (about 7 seconds observed), then releases the roughly 4 GiB model when the worker exits. The app does not keep those weights resident while idle. This preserves assessment cancellation and crash isolation on the 8 GB M1 target.

## Why turbo

The November 2026 synthetic benchmark (worker -61 artifact) used 60-second Italian and English macOS `say` clips with planted learner mistakes, rate changes, and noise on an M1 Pro with 32 GB RAM. These are screening results, not real learner validation.

| Model | Planted errors retained | Mean normalized WER | Download | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| `large-v3-turbo` | 51/52 | 1.51% | 1.62 GB | 4.03 GiB |
| `small` | 45/52 | 3.85% | 0.486 GB | 1.87 GiB |
| `large-v3` | 50/52 | See source results | 3.091 GB | 7.91 GiB |

Turbo took 30.1–35.3 seconds for clean 60-second clips and 87.2 seconds (Italian) or 153.7 seconds (English) for clean 120-second clips. Both `large-v3` 120-second probes reached a 900-second timeout. The benchmark host had other work running, so timings are observed wall time, not an isolated performance limit.

The **8 GB M1** target was not tested directly. Turbo's roughly 4 GiB process peak suggests it may fit, but other apps or macOS pressure may cause swapping and slower assessments. `large-v3` approached 8 GiB for the benchmark process alone. Validate actual 8 GB hardware and natural learner speech before a release claim about performance or accuracy.

## Language handling

The learner's practice language from Session setup is passed to the local transcription decoder. A short independent language detection still supplies the assessment's mismatch check. If detection is unavailable, the decoder keeps the expected language; it does not invent a confident mismatch. Cloud ASR settings are unchanged.
