"""Join native and Qwen serving times to the independent, stopped definition grades."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.etym import affix_definition_data as base
from scripts.etym import unlisted_head_references as data

ASSESS = data.NATIVE.with_name("unlisted_head_assessment")
OUT = data.NATIVE.with_name("unlisted_head_cost")
ARMS = ("masked", "edit", "base", "attested", "head", "page")
READERS = ("primary", "secondary")


def totals(values):
    present = [x for x in values if x is not None]
    base.check(all(isfinite(x) and x >= 0 for x in present), "Invalid latency")
    return dict(observed=len(present), expected=len(values), observed_seconds=sum(present),
                seconds=sum(present) if len(present) == len(values) else None)


def summarize(rows):
    result = {"families": len(rows)}
    for arm in ("masked", "head", "page"):
        times = totals([r["seconds"][arm] for r in rows])
        whole = {}
        for reviewer in READERS:
            grades = [r["grades"][reviewer][arm] for r in rows if r["available"]]
            whole[reviewer] = dict(graded=len(grades), stopped_whole=sum(grades))
        result[arm] = dict(timing=times, quality=whole)
    return result


def measure(native_sha, qwen_sha, grade_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    grade = base.read(ASSESS / "result.json", grade_sha)
    packets = base.read(ASSESS / "packet_seal.json", grade["packets_sha256"])
    base.check(packets["native"] == native_sha and packets["qwen"] == qwen_sha and
               packets["availability"] == data.AVAILABILITY_SHA256, "Assessments refer to other releases")
    availability = data.authenticate(native_sha, qwen_sha)
    native = base.read(data.NATIVE / "freeze.json", native_sha)
    qwen = base.read(data.QWEN / "freeze.json", qwen_sha)
    cost = base.read(data.QWEN / "cost.json", qwen["files"]["cost.json"])
    plan = base.read(data.QWEN / "requests.json", qwen["files"]["requests.json"])
    responses = base.read(data.QWEN / "responses.json", qwen["files"]["responses.json"])["cases"]
    costs = {}
    for physical, observed in zip(plan["physical"], cost["physical"], strict=True):
        pid = physical["physical_id"]
        base.check(pid == observed["physical_id"] and pid not in costs and
                   physical["request_sha256"] == observed["request_sha256"], "Wrong physical request")
        costs[pid] = observed
    votes = {}
    for v in base.records(ASSESS / "judgments.jsonl.gz", grade["judgments_sha256"]):
        k = (v["id"], v["reviewer"], v["arm"])
        base.check(k not in votes and type(v["stopped_whole"]) is bool, "Duplicate or invalid ballot entry")
        votes[k] = v
    outputs = base.records(data.NATIVE / "emissions.jsonl.gz", native["files"]["emissions.jsonl.gz"])
    rows = []
    charged = set()
    for src, n, q, request in zip(availability["cases"], outputs, responses, plan["cases"], strict=True):
        key = src["id"]
        base.check(all(r["id"] == key and r["group"] == src["group"] and r["split"] == src["split"]
                       for r in (n, q, request)), "Detached recipient")
        grades = {reviewer: {} for reviewer in READERS}
        if src["available"]:
            for reviewer in READERS:
                for arm in ARMS:
                    v = votes.pop((key, reviewer, arm))
                    output = q["arms"][arm] if arm in ("head", "page") else n["arms"][arm]
                    base.check(all(output[k] == v[k] for k in ("png", "stop")) and v["group"] == n["group"]
                               and v["split"] == n["split"], "Grade differs from actual pixels or stop")
                    grades[reviewer][arm] = v["stopped_whole"]
        seconds = {"masked": n["seconds"]["head_to_masked"], "page_build": n["seconds"]["head_and_page"]}
        physical = {}
        for arm in ("head", "page"):
            emitted = q["arms"][arm]
            pid = request["arms"][arm]["physical_id"]
            c = costs[pid]
            base.check(emitted["physical_id"] == pid and emitted["request_sha256"] == c["request_sha256"]
                       and emitted["http_seconds"] == c["http_seconds"] and emitted["stop"] == c["stop"],
                       "Reply and physical cost differ")
            physical[arm] = pid
            charged.add(pid)
            seconds[arm] = c["http_seconds"]
        if seconds["page"] is not None:
            seconds["page"] += seconds["page_build"]
        rows.append(dict(id=key, group=n["group"], split=n["split"], available=src["available"],
                         physical=physical, seconds=seconds, grades=grades))
    base.check(not votes and charged == costs.keys() and len(rows) == 48, "Incomplete grade/cost accounting")
    split_results = {}
    for split in base.SPLITS:
        group = [r for r in rows if r["split"] == split]
        split_results[split] = summarize(group)
        for reviewer in READERS:
            for arm in ("masked", "head", "page"):
                measured = split_results[split][arm]["quality"][reviewer]["stopped_whole"]
                official = grade["reviewers"][reviewer]["splits"][split]["arms"][arm]["stopped_whole"]
                base.check(measured == official, "Independent whole-count disagreement")

    result = dict(all_sources=summarize(rows), after_first_source=summarize(rows[1:]), splits=split_results,
                  graded_sources=summarize([r for r in rows if r["available"]]),
                  model_restore_seconds=native["restore_seconds"], first_source=rows[0]["seconds"],
                  physical_http=totals([c["http_seconds"] for c in costs.values()]),
                  scopes={
                      "masked": "CPU elapsed from original head PNG bytes through page construction and answer PNG or abstention.",
                      "head": "Measured local 8B HTTP seconds for this head. The server may load the model on its first request.",
                      "page": "Measured CPU head-to-page seconds plus the HTTP time of the corresponding original answer. On a missing page this includes the head fallback.",
                      "physical_http": "Each actual request counted once across both 8B conditions. Each stand-alone condition includes its own calls.",
                      "restore": "Native model restore in the CPU process is separate. Process startup, total workstation energy and grader time are outside these timings."
                  }, native_sha256=native_sha, qwen_sha256=qwen_sha, grade_sha256=grade_sha)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        cases = stage / "cases.jsonl.gz"
        cases.write_bytes(gzip.compress(b"".join((json.dumps(r, allow_nan=False)+"\n").encode() for r in rows), mtime=0))
        result["cases_sha256"] = base.sha(cases)
        (stage / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
        stage.rename(OUT)
    return base.sha(OUT / "result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "qwen", "grade"):
        parser.add_argument("--" + name + "-sha", required=True)
    args = parser.parse_args()
    print(measure(args.native_sha, args.qwen_sha, args.grade_sha))
