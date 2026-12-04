"""Join first-party elapsed times and masked whole-definition votes on the same pictures."""
import argparse
import gzip
import json
from pathlib import Path

from scripts.etym import affix_definition_data as data


ASSESS = data.RESERVATION.parent
PUBLIC = ASSESS.parent / "visual_derivative_serving"


def lines(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def summarize(rows):
    http = [row["http_seconds"] for row in rows if row["http_seconds"] is not None]
    native = sum(row["masked_seconds"] for row in rows)
    return dict(n=len(rows), masked_seconds=native, http_timed=len(http),
                http_seconds=sum(http), http_to_native=sum(http) / native if len(http) == len(rows) and native else None)


def compare(native_sha, qwen_sha, assessment_sha):
    data.authenticate(native_sha, qwen_sha)
    outcome = data.read(ASSESS / "result.json", assessment_sha)
    votes_path = ASSESS / "judgments.jsonl.gz"
    if data.sha(votes_path) != outcome["files"][votes_path.name]:
        raise ValueError("Detached meaning judgments")
    by_key = {(r["id"], r["reviewer"], r["arm"]): r for r in lines(votes_path)}
    native_rows = {r["id"]: r for s in data.SPLITS for r in lines(data.NATIVE / (s + ".emissions.jsonl.gz"))}
    answers = json.loads((data.QWEN / "responses.json").read_bytes())["cases"]
    costs = json.loads((data.QWEN / "cost.json").read_bytes())["cases"]
    enrollment = json.loads(data.RESERVATION.read_bytes())["cases"]
    rows = []
    for slot, answer, cost in zip((r for s in data.SPLITS for r in enrollment[s]), answers, costs, strict=True):
        sid = slot["id"]
        src = native_rows[sid]
        if not (cost["id"] == answer["id"] == sid and answer["source"] == src["source"] == slot["source"]):
            raise ValueError("Changed cost or reply address")
        row = dict(id=sid, source=src["source"], split=slot["split"], group=slot["group"],
                   masked_seconds=src["masked_seconds"], http_seconds=cost["http_seconds"])
        for reader in ("primary", "secondary"):
            row[reader] = {}
            for arm, original in (("masked", src["arms"]["masked"]), ("qwen", answer)):
                vote = by_key[sid, reader, arm]
                if (vote["png"], vote["stop"]) != (original["png"], original["stop"]):
                    raise ValueError("Wrong graded output")
                row[reader][arm] = vote["stopped_whole"]
        rows.append(row)
    results = {}
    for split in data.SPLITS:
        panel = [r for r in rows if r["split"] == split]
        if len(panel) != 24 or len({r["group"] for r in panel}) != 24:
            raise ValueError("Wrong family panel")
        results[split] = summarize(panel)
        for reader in ("primary", "secondary"):
            pairs = [(r[reader]["masked"], r[reader]["qwen"]) for r in panel]
            results[split][reader] = dict(both=pairs.count((True, True)), masked_only=pairs.count((True, False)),
                                          qwen_only=pairs.count((False, True)), neither=pairs.count((False, False)))
    result = dict(native=native_sha, qwen=qwen_sha, assessment=assessment_sha, judges=outcome["files"][votes_path.name],
                  all=summarize(rows), after_first_qwen_request=summarize(rows[1:]), splits=results, cases=rows)
    PUBLIC.mkdir(exist_ok=True)
    with (PUBLIC / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "qwen", "assessment"):
        parser.add_argument("--" + name + "-sha", required=True)
    a = parser.parse_args()
    compare(a.native_sha, a.qwen_sha, a.assessment_sha)
