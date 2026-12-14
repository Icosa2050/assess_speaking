"""Aggregate judge results. Usage: python score.py RUNS_DIR CORPUS_JSONS... --judges j1.jsonl j2.jsonl"""
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from identity import judge_input_hash  # noqa: E402

args = sys.argv[1:]
ji = args.index("--judges")
runs_dir, corpora, judge_files = args[0], args[1:ji], args[ji + 1:]
cases = {c["id"]: c for f in corpora for c in json.load(open(f))}
rows = {}
for f in sorted(glob.glob(f"{runs_dir}/*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        rows[(r["arm"], r["case"], r["run"])] = r

# price per 1M tokens (input, output) for estimates where the tool reports none
PRICE = {"codex:gpt-6.2-sol": (2.0, 10.0)}


def cost_of(r):
    u = r.get("usage") or {}
    calls = u.get("calls") if isinstance(u, dict) and "calls" in u else [u]
    if not calls:
        return None
    total = 0.0
    for c in calls:
        if not c:
            return None
        if c.get("cost") is not None:
            total += float(c["cost"])
        elif c.get("total_tokens") is not None:
            total += c["total_tokens"] / 1e6 * 4.0  # codex: blended estimate, incl. agent system prompt
        else:
            return None
    return total


judged = defaultdict(dict)  # (arm, case, run) -> judge identity -> score
agree = defaultdict(lambda: [0, 0])
for jf in judge_files:
    latest_scores = {}
    for line in open(jf):
        j = json.loads(line)
        if not isinstance(j.get("scores"), dict) or not j["scores"]:
            continue
        case = cases.get(j["case"])
        current = [rows.get((arm, j["case"], j["run"])) for arm in j["labels"].values()]
        if case is None or any(row is None for row in current):
            continue
        if j.get("input_hash") != judge_input_hash(case, current):
            continue
        judge_id = j.get("judge")
        if not isinstance(judge_id, str) or not judge_id:
            continue
        for lab, arm in j["labels"].items():
            s = j["scores"].get(lab)
            if s:
                latest_scores[(arm, j["case"], j["run"], judge_id)] = s
    for (arm, case_id, run, judge_id), score in latest_scores.items():
        judged[(arm, case_id, run)][judge_id] = score

# inter-judge agreement on found / explanation
for key, scores_by_judge in judged.items():
    ss = list(scores_by_judge.values())
    if len(ss) < 2:
        continue
    a, b = ss[0], ss[1]
    for eid in cases[key[1]]and [e["id"] for e in cases[key[1]]["key"]]:
        ea, eb = (a.get("errors") or {}).get(eid, {}), (b.get("errors") or {}).get(eid, {})
        agree["found"][0] += ea.get("found") == eb.get("found"); agree["found"][1] += 1
        if ea.get("found") and eb.get("found"):
            agree["explanation"][0] += ea.get("explanation") == eb.get("explanation"); agree["explanation"][1] += 1


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(subset_real, subset_ids=None):
    out = {}
    arms = sorted({k[0] for k in rows})
    for arm in arms:
        keys = [k for k in rows if k[0] == arm and cases.get(k[1]) and cases[k[1]]["real"] == subset_real
                and (subset_ids is None or k[1] in subset_ids)]
        if not keys:
            continue
        m = defaultdict(list)
        found_by_err = defaultdict(list)
        for k in keys:
            r, c, ss = rows[k], cases[k[1]], list(judged.get(k, {}).values())
            m["latency"].append(r["latency_s"]); m["cost"].append(cost_of(r))
            m["failed"].append(1 if (not r.get("output") or r["output"].startswith("[No AI feedback")) else 0)
            if not ss:
                continue
            for e in c["key"]:
                f = [bool((s.get("errors") or {}).get(e["id"], {}).get("found")) for s in ss]
                ok = [bool((s.get("errors") or {}).get(e["id"], {}).get("correction_ok")) and fi for s, fi in zip(ss, f)]
                ex = [(s.get("errors") or {}).get(e["id"], {}).get("explanation", "none") for s in ss]
                m["spoken"].append(mean(f)); m["fix_ok"].append(mean(ok))
                if e["in_transcript"]:
                    m["in_tx_found"].append(mean(f))
                    m["in_tx_fully"].append(mean([o and x == "right" for o, x in zip(ok, ex)]))
                m["fully"].append(mean([o and x == "right" for o, x in zip(ok, ex)]))
                for fi, x in zip(f, ex):
                    if fi:
                        m["exp_right"].append(x == "right"); m["exp_wrong"].append(x == "wrong"); m["exp_vague"].append(x == "vague")
                found_by_err[(k[1], e["id"])].append(round(mean(f)))
                vb = [ (s.get("verbatim") or {}).get(e["id"]) for s in ss if isinstance(s.get("verbatim"), dict)]
                if arm.startswith("audio:") and vb:
                    m["verbatim"].append(mean([bool(v) for v in vb if v is not None]))
            m["wrong_claims"].append(mean([len(s.get("wrong_claims") or []) for s in ss]))
            m["needless"].append(mean([s.get("needless_edits") or 0 for s in ss]))
            m["extra"].append(mean([s.get("extra_valid") or 0 for s in ss]))
            # A judge flag on a case with no planted trap cannot be blame of a known ASR artefact.
            m["asr_blamed"].append(mean([bool(s.get("asr_artifact_blamed")) for s in ss]) if c["traps"] else 0)
            if any(not e["in_transcript"] for e in c["key"]):
                m["asr_hidden_blame_votes"].extend(bool(s.get("asr_artifact_blamed")) for s in ss)
            m["action"].append(mean([s.get("actionability") for s in ss]))
            m["level"].append(mean([s.get("level_fit") for s in ss]))
        cons = [len(set(v)) == 1 for v in found_by_err.values() if len(v) >= 2]
        out[arm] = {
            "n": len(keys),
            "spoken_found": mean(m["spoken"]), "in_tx_found": mean(m["in_tx_found"]),
            "in_tx_fully": mean(m["in_tx_fully"]), "fix_ok": mean(m["fix_ok"]),
            "fully_correct": mean(m["fully"]), "exp_right": mean(m["exp_right"]), "exp_wrong": mean(m["exp_wrong"]),
            "exp_vague": mean(m["exp_vague"]), "wrong_claims": mean(m["wrong_claims"]), "needless": mean(m["needless"]),
            "extra_valid": mean(m["extra"]), "asr_blamed": mean(m["asr_blamed"]), "action": mean(m["action"]),
            "asr_hidden_blame_votes": sum(m["asr_hidden_blame_votes"]),
            "asr_hidden_judgments": len(m["asr_hidden_blame_votes"]),
            "level": mean(m["level"]), "consistency": mean(cons), "verbatim": mean(m["verbatim"]),
            "latency_med": statistics.median(m["latency"]), "cost_mean": mean(m["cost"]) if all(value is not None for value in m["cost"]) else None, "failed": sum(m["failed"]),
            "n_errors_judged": len(m["spoken"]),
        }
    return out


def fmt(v, pct=False, d=2):
    if v is None:
        return "–"
    return f"{100*v:.0f}%" if pct else f"{v:.{d}f}"


release_cases = {case_id for case_id, case in cases.items()
                 if not case["real"] and case.get("suite") != "supplemental_0_2"}
supplemental_cases = {case_id for case_id, case in cases.items()
                      if not case["real"] and case.get("suite") == "supplemental_0_2"}
for kind, real, subset_ids in (("Expanded synthetic set", False, None),
                              ("0.1.0 release suite", False, release_cases),
                              ("P3 supplemental / 0.2", False, supplemental_cases),
                              ("Real P2 takes", True, None)):
    if subset_ids is not None and not subset_ids:
        continue
    subset = [case for case_id, case in cases.items()
              if case["real"] == real and (subset_ids is None or case_id in subset_ids)]
    label = f"{kind} ({len(subset)} cases, {sum(len(case['key']) for case in subset)} planted spoken errors, 3 runs)"
    res = summarize(real, subset_ids)
    print(f"\n### {label}\n")
    print("| Arm | Spoken errors found | Of errors in transcript | Correct fix | Fully correct (fix+rule) | Wrong rule (of found) | Other false claims / output | Needless edits / output | ASR artefact blamed | Actionability 0–2 | Level fit 0–2 | Run-to-run consistency | Verbatim kept (audio) | Median latency s | Cost / session $ | No feedback |")
    print("|---|" + "---:|" * 15)
    for arm, s in sorted(res.items(), key=lambda kv: -(kv[1]["fully_correct"] or 0)):
        print(f"| {arm} | {fmt(s['spoken_found'],1)} | {fmt(s['in_tx_found'],1)} | {fmt(s['fix_ok'],1)} | {fmt(s['fully_correct'],1)} | {fmt(s['exp_wrong'],1)} | {fmt(s['wrong_claims'])} | {fmt(s['needless'])} | {fmt(s['asr_blamed'],1)} | {fmt(s['action'])} | {fmt(s['level'])} | {fmt(s['consistency'],1)} | {fmt(s['verbatim'],1)} | {s['latency_med']:.0f} | {fmt(s['cost_mean'],d=3)} | {s['failed']}/{s['n']} |")
print("\nInter-judge agreement:", {k: f"{v[0]}/{v[1]} = {100*v[0]/max(1,v[1]):.0f}%" for k, v in agree.items()})

hidden = [
    {"case": case_id, "error": error["id"], "note": error["note"]}
    for case_id, case in cases.items() if not case["real"]
    for error in case["key"] if not error["in_transcript"]
]
print("\n### 0.1.0 default Tutor release gate\n")
arm = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
result = summarize(False, release_cases).get(arm)
if result is None:
    print("FAIL: no default Tutor arm")
    raise SystemExit(1)
arm_rows = [key for key in rows if key[0] == arm and key[1] in release_cases]
fully_judged = all(len(judged.get(key, [])) == 2 for key in arm_rows)
case_coverage = all(len({key[2] for key in arm_rows if key[1] == case_id and len(judged.get(key, [])) == 2}) >= 3
                    for case_id in release_cases)
conditional_fully = (result["in_tx_fully"] or 0) / max(result["in_tx_found"] or 0, 1e-9)
checks = {
    "all sessions have two blind judges": fully_judged and len(arm_rows) >= len(release_cases) * 3,
    "at least three judged runs per synthetic case": case_coverage,
    "input-error recall >= 95%": (result["in_tx_found"] or 0) >= 0.95,
    "fully correct among found >= 90%": conditional_fully >= 0.90,
    "false claims per session <= 0.3": result["wrong_claims"] is not None and result["wrong_claims"] <= 0.3,
    "known ASR artefacts never blamed": result["asr_blamed"] == 0,
    "zero no-feedback sessions": result["failed"] == 0,
}
def report_metrics(summary):
    if summary is None:
        return None
    return {"sessions": summary["n"], "input_error_recall": summary["in_tx_found"],
            "fully_correct_of_found": (summary["in_tx_fully"] or 0) / max(summary["in_tx_found"] or 0, 1e-9),
            "false_claims_per_session": summary["wrong_claims"], "needless_edits_per_session": summary["needless"],
            "asr_artifact_blamed_rate": summary["asr_blamed"], "no_feedback_sessions": summary["failed"],
            "asr_hidden_case_blame": {"flagged_judgments": summary["asr_hidden_blame_votes"],
                                      "judge_responses": summary["asr_hidden_judgments"]}}


supplemental_rows = [key for key in rows if key[0] == arm and key[1] in supplemental_cases]
supplemental_judged_per_case = {
    case_id: len({key[2] for key in supplemental_rows
                  if key[1] == case_id and len(judged.get(key, {})) == 2})
    for case_id in sorted(supplemental_cases)
}
print(json.dumps({"arm": arm, "release_case_ids": sorted(release_cases),
                  "sessions": len(arm_rows), "input_error_recall": result["in_tx_found"],
                  "fully_correct_of_found": conditional_fully, "false_claims_per_session": result["wrong_claims"],
                  "asr_artifact_blamed_rate": result["asr_blamed"], "no_feedback_sessions": result["failed"],
                  "asr_hidden_spoken_errors": hidden,
                  "asr_hidden_case_blame": {"flagged_judgments": result["asr_hidden_blame_votes"],
                                            "judge_responses": result["asr_hidden_judgments"]},
                  "expanded_synthetic": report_metrics(summarize(False).get(arm)),
                  "supplemental_0_2": {
                      "case_ids": sorted(supplemental_cases),
                      "fully_judged_sessions": sum(supplemental_judged_per_case.values()),
                      "fully_judged_per_case": supplemental_judged_per_case,
                      "all_cases_have_three_judged_runs": bool(supplemental_cases) and all(
                          count >= 3 for count in supplemental_judged_per_case.values()),
                      "expected_sessions": len(supplemental_cases) * 3,
                      "metrics": report_metrics(summarize(False, supplemental_cases).get(arm)),
                      "per_case": {case_id: report_metrics(summarize(False, {case_id}).get(arm))
                                   for case_id in sorted(supplemental_cases)},
                  },
                  "checks": checks}, indent=2))
raise SystemExit(0 if all(checks.values()) else 1)
