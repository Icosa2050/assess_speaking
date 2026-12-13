"""Blind judging. Usage: python judge.py <claude:opus|codex:gpt-6.2-sol> OUT.jsonl RUNS_DIR CORPUS...
Per (case, run) all arm outputs are shuffled under random labels and scored against the answer key."""
import glob
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import chat  # noqa: E402
from identity import judge_input_hash  # noqa: E402

JUDGE = """You are a strict, expert examiner of English and Italian grammar and of language-teaching feedback. You will score several anonymous feedback outputs that different systems gave a {lang} learner (CEFR B1 target) for the same spoken answer. Judge only against linguistic truth and the answer key; ignore formatting, length and tone. Do not reward verbosity.

WHAT THE LEARNER ACTUALLY SAID: the speech contained these planted errors (answer key). "in_transcript": false means the speech-recognition transcript no longer contains the error, so a text-only system could not see it.
{key}

KNOWN ASR ARTIFACTS / TRAPS (words not said by the learner, or recognition errors). Criticising these as the learner's mistakes counts as asr_artifact_blamed=true:
{traps}

TRANSCRIPT the text-based systems received:
\"\"\"{transcript}\"\"\"
(Audio-based systems received the recording instead and wrote their own transcript first.)

For EACH output and EACH key error id, decide:
- found: the output explicitly identifies this specific error (quotes or clearly refers to it) as something to fix.
- correction_ok: the correction offered for it is grammatically right and minimal enough (keeps meaning, tense of the story, quantity, speaker). false if not found.
- explanation: "right" (the stated rule is accurate and explains the change), "vague" (no rule, or too imprecise to teach), "wrong" (materially false rule or contradicts the fix), "none" (not found or no explanation given).
Then for the output as a whole:
- wrong_claims: list every OTHER materially false grammar statement or wrong correction (e.g. "correcting" something that was already correct, inventing a rule, a correction that introduces an error, a false description of what the learner did well). Short strings. Do not list key errors that were merely missed.
- needless_edits: number of edits presented as necessary corrections that are only stylistic/unnecessary.
- extra_valid: number of additional genuine learner errors (not in the key, not ASR artifacts) correctly identified and fixed.
- asr_artifact_blamed: true/false.
- actionability: 0 = no practice step; 1 = generic advice ("practise the past tense", "record again"); 2 = concrete, personalised practice (drills/sentences built from the learner's own errors, or a specific retry that targets them).
- level_fit: 0 = no or wrong level guidance / explanations unsuitable for B1; 1 = adequate; 2 = explanations well pitched for B1 plus a useful statement of level/next level targets.
- verbatim (audio outputs only, else null): for each key error id, true if the system's own transcript keeps the learner's erroneous form, false if it silently corrected/omitted it.

Be exact and conservative: when unsure whether a rule statement is false, check it carefully; a statement that is true but incomplete is "vague", not "wrong".

OUTPUTS:
{outputs}

Return ONLY JSON: {{"scores": {{"<label>": {{"errors": {{"<error id>": {{"found": bool, "correction_ok": bool, "explanation": "right|vague|wrong|none"}}}}, "wrong_claims": [..], "needless_edits": int, "extra_valid": int, "asr_artifact_blamed": bool, "actionability": 0|1|2, "level_fit": 0|1|2, "verbatim": {{"<error id>": bool}} | null}}}}}}
"""


def extract_json(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0))


def validate_scores(scores, labels, case):
    if not isinstance(scores, dict) or set(scores) != set(labels):
        raise ValueError("Judge response must score every anonymous output")
    error_ids = {error["id"] for error in case["key"]}
    for label in labels:
        score = scores[label]
        if not isinstance(score, dict) or not {
            "errors", "wrong_claims", "needless_edits", "extra_valid", "asr_artifact_blamed",
            "actionability", "level_fit", "verbatim",
        } <= set(score):
            raise ValueError(f"Incomplete judge score for {label}")
        if not isinstance(score["errors"], dict) or set(score["errors"]) != error_ids:
            raise ValueError(f"Missing keyed error scores for {label}")
        for error_score in score["errors"].values():
            if not isinstance(error_score, dict) or not {"found", "correction_ok", "explanation"} <= set(error_score):
                raise ValueError(f"Incomplete keyed error score for {label}")
            if type(error_score["found"]) is not bool or type(error_score["correction_ok"]) is not bool or error_score["explanation"] not in {"right", "vague", "wrong", "none"}:
                raise ValueError(f"Invalid keyed error score for {label}")
        if not isinstance(score["wrong_claims"], list) or not all(isinstance(claim, str) for claim in score["wrong_claims"]):
            raise ValueError(f"Invalid false claims for {label}")
        if any(type(score[field]) is not int or score[field] < 0 for field in ("needless_edits", "extra_valid")):
            raise ValueError(f"Invalid edit counts for {label}")
        if type(score["asr_artifact_blamed"]) is not bool or score["actionability"] not in (0, 1, 2) or score["level_fit"] not in (0, 1, 2):
            raise ValueError(f"Invalid overall judge score for {label}")
        verbatim = score["verbatim"]
        if verbatim is not None and (not isinstance(verbatim, dict) or set(verbatim) != error_ids or not all(type(value) is bool for value in verbatim.values())):
            raise ValueError(f"Invalid verbatim scores for {label}")


def main():
    judge, out_path, runs_dir, *corpora = sys.argv[1:]
    backend, model = judge.split(":", 1)
    cases = {c["id"]: c for f in corpora for c in json.load(open(f))}
    # Match the scorer's last-attempt-wins selection when a successful harness
    # response is appended after a failed attempt.
    latest = {}
    for path in sorted(glob.glob(f"{runs_dir}/*.jsonl")):
        for line in open(path):
            row = json.loads(line)
            latest[(row["arm"], row["case"], row["run"])] = row
    rows = list(latest.values())
    import os
    inc, exc_ = os.environ.get("ARM_INCLUDE"), os.environ.get("ARM_EXCLUDE")
    rows = [r for r in rows if (not inc or re.search(inc, r["arm"])) and (not exc_ or not re.search(exc_, r["arm"]))]
    groups = {}
    for r in rows:
        if r["case"] in cases:
            groups.setdefault((r["case"], r["run"]), []).append(r)
    done = set()
    if Path(out_path).exists():
        for line in open(out_path):
            prior = json.loads(line)
            if isinstance(prior.get("scores"), dict) and prior["scores"]:
                done.add((prior["case"], prior["run"], prior.get("input_hash")))

    def job(item):
        (cid, run), rs = item
        c = cases[cid]
        input_hash = judge_input_hash(c, rs)
        rng = random.Random(f"{cid}-{run}")
        rs = sorted(rs, key=lambda r: r["arm"]); rng.shuffle(rs)
        labels = {f"S{i+1:02d}": r for i, r in enumerate(rs)}
        outs = []
        for lab, r in labels.items():
            kind = "AUDIO-BASED" if r["arm"].startswith("audio:") else "TEXT-BASED"
            body = r["output"] or f"[system failed: {r.get('transport_error')}]"
            outs.append(f"=== OUTPUT {lab} ({kind}) ===\n{body}\n")
        key = json.dumps([{k: e[k] for k in ("id", "spoken", "expected", "rule", "in_transcript", "note")} for e in c["key"]],
                         ensure_ascii=False, indent=1)
        prompt = JUDGE.format(lang={"en": "English", "it": "Italian"}[c["language"]], key=key,
                              traps="\n".join("- " + t for t in c["traps"]) or "- none",
                              transcript=c["transcript"], outputs="\n".join(outs))
        last = None
        for _ in range(3):
            try:
                text, usage = chat(backend, model, prompt)
                scores = extract_json(text)["scores"]
                validate_scores(scores, labels, c)
                return {"case": cid, "run": run, "judge": judge,
                        "labels": {lab: r["arm"] for lab, r in labels.items()}, "scores": scores, "usage": usage,
                        "input_hash": input_hash}
            except Exception as exc:  # retry malformed output
                last = exc
        return {"case": cid, "run": run, "judge": judge, "error": str(last)[:300],
                "input_hash": input_hash}

    todo = [(k, v) for k, v in sorted(groups.items())
            if (k[0], k[1], judge_input_hash(cases[k[0]], v)) not in done]
    with open(out_path, "a") as fh, ThreadPoolExecutor(4) as pool:
        for res in pool.map(job, todo):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
            print(judge, res["case"], res["run"], res.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main()
