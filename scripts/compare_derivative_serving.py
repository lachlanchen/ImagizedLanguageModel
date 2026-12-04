"""Join first-party elapsed times and masked whole-definition votes on the same pictures."""
import argparse
import gzip
import json

from scripts.etym import affix_definition_data as data
from scripts.write_tla_glossary import immutable


ASSESS = data.RESERVATION.parent
PUBLIC = ASSESS.parent / "visual_derivative_serving"


def lines(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def summarize(rows):
    http = [row["http_seconds"] for row in rows if row["http_seconds"] is not None]
    native = sum(row["masked_seconds"] for row in rows)
    http_total = sum(http)
    all_timed = len(http) == len(rows)
    costs = {}
    for reader in ("primary", "secondary"):
        native_hits = sum(row[reader]["masked"] for row in rows)
        qwen_hits = sum(row[reader]["qwen"] for row in rows)
        costs[reader] = dict(
            native_stopped_whole=native_hits, qwen_stopped_whole=qwen_hits,
            native_seconds_per_stopped_whole=native / native_hits if native_hits else None,
            http_seconds_per_stopped_whole=http_total / qwen_hits if qwen_hits and all_timed else None,
        )
    return dict(n=len(rows), masked_seconds=native, http_timed=len(http),
                http_seconds=http_total, http_to_native=http_total / native if all_timed and native else None,
                cost_per_credited_answer=costs)


def compare(native_sha, qwen_sha, assessment_sha):
    data.authenticate(native_sha, qwen_sha)
    outcome = data.read(ASSESS / "result.json", assessment_sha)
    votes_path = ASSESS / "judgments.jsonl.gz"
    if data.sha(votes_path) != outcome["files"][votes_path.name]:
        raise ValueError("Detached meaning judgments")
    by_key = {(r["id"], r["reviewer"], r["arm"]): r for r in lines(votes_path)}
    native_rows = {r["id"]: r for s in data.SPLITS for r in lines(data.NATIVE / (s + ".emissions.jsonl.gz"))}
    answers = json.loads((data.QWEN / "responses.json").read_bytes())["cases"]
    cost_receipt = json.loads((data.QWEN / "cost.json").read_bytes())
    costs = cost_receipt["cases"]
    native_seal = data.read(data.NATIVE / "freeze.json", native_sha)
    restore = native_seal["restore_seconds"]["masked"]
    enrollment = json.loads(data.RESERVATION.read_bytes())["cases"]
    rows = []
    for slot, answer, cost in zip((r for s in data.SPLITS for r in enrollment[s]), answers, costs, strict=True):
        sid = slot["id"]
        src = native_rows[sid]
        if not (cost["id"] == answer["id"] == sid and answer["source"] == src["source"] == slot["source"]
                and cost["http_seconds"] == answer["http_seconds"] and cost["stop"] == answer["stop"]):
            raise ValueError("Changed cost or reply address")
        row = dict(id=sid, source=src["source"], split=slot["split"], group=slot["group"],
                   masked_png=src["arms"]["masked"]["png"], masked_stop=src["arms"]["masked"]["stop"],
                   masked_seconds=src["masked_seconds"], http_seconds=cost["http_seconds"])
        for reader in ("primary", "secondary"):
            row[reader] = {}
            for arm, original in (("masked", src["arms"]["masked"]), ("qwen", answer)):
                vote = by_key[sid, reader, arm]
                if (vote["png"], vote["stop"], vote["split"], vote["group"]) != (
                    original["png"], original["stop"], slot["split"], slot["group"]
                ):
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
                  native_model_restore_seconds=restore,
                  native_restore_plus_selected_calls_seconds=restore + sum(r["masked_seconds"] for r in rows),
                  qwen_server_seconds=cost_receipt["resources"]["server_seconds"],
                  native_timing="Calls include optical decoding and answer PNG rendering on one CPU with a restored model.",
                  qwen_timing="Recorded HTTP calls include server-side loading, prompt evaluation and generation.",
                  all=summarize(rows), after_first_qwen_request=summarize(rows[1:]), splits=results, cases=rows)
    path = PUBLIC / "result.json"
    immutable(path, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    return data.sha(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "qwen", "assessment"):
        parser.add_argument("--" + name + "-sha", required=True)
    a = parser.parse_args()
    print(compare(a.native_sha, a.qwen_sha, a.assessment_sha))
