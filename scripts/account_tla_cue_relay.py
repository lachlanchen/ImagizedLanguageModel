"""Compare the paired lexical relay costs with the original image and repeat grades."""

import argparse
from collections import Counter
import json

from scripts.score_tla_glossary_cost import EVIDENCE, QWEN, load
from scripts.etym import tla_translation_data as data

RELAY = EVIDENCE / "tla_glossary_relay"
ASSESS = EVIDENCE / "tla_cue_only_assessment"
OUT = EVIDENCE / "tla_cue_relay_accounting"
METRICS = (
    "request_bytes",
    "prompt_eval_count",
    "eval_count",
    "prompt_eval_duration",
    "eval_duration",
    "http_seconds",
)


def compare(pairs, key):
    supported = [
        (r["pictured"][key], r["relay"][key])
        for r in pairs
        if r["pictured"][key] is not None and r["relay"][key] is not None
    ]
    unit = 1e9 if key.endswith("_duration") else 1.0
    a = sum(v[0] for v in supported) / unit
    b = sum(v[1] for v in supported) / unit
    return dict(
        observed=len(supported),
        pictured=a,
        relay=b,
        ratio_pictured_over_relay=a / b if b else None,
        relay_less=sum(y < x for x, y in supported),
        equal=sum(y == x for x, y in supported),
        relay_more=sum(y > x for x, y in supported),
    )


def score(relay_sha, assessment_sha):
    relay = load(RELAY / "freeze.json", relay_sha)
    assessment = load(ASSESS / "result.json", assessment_sha)
    cost = load(RELAY / "cost.json", relay["files"]["cost.json"])
    votes_path = ASSESS / "judgments.jsonl.gz"
    if data.file_hash(votes_path) != assessment["files"][votes_path.name]:
        raise ValueError("Changed regrading")
    votes = {(r["id"], r["arm"]): r for r in data.records(votes_path)}
    if len(votes) != 64:
        raise ValueError("Missing paired grades")
    pairs = cost["pairs"]
    result = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        idx = {r["id"]: r for r in pairs if r["split"] == split}
        if len(idx) != 16:
            raise ValueError("Incomplete cost panel")
        primary = load(
            QWEN / "freeze.json",
            relay["bindings"][str((QWEN / "freeze.json").relative_to(data.ROOT))],
        )
        for mode, ballot_arm, folder, seal in (
            ("context", "full", QWEN, primary),
            ("relay", "relay", RELAY, relay),
        ):
            name = prefix + "emissions.json"
            rows = load(folder / name, seal["files"][name])["cases"]
            for row in rows:
                v = votes.pop((row["id"], ballot_arm))
                if (v["png"], v["stop"], v["component"], v["split"]) != (
                    row["arms"][mode]["png"],
                    row["arms"][mode]["stop"],
                    row["component"],
                    split,
                ):
                    raise ValueError("Ballot references a different answer")
                idx[row["id"]][mode + "_whole"] = v["stopped_whole"]
        result[split] = summarize(list(idx.values()))
    if votes:
        raise ValueError("Unjoined regrade")
    result["all"] = summarize(pairs)
    result.update(
        relay_sha256=relay_sha,
        assessment_sha256=assessment_sha,
        script_sha256=data.file_hash(__file__),
        cost_sha256=relay["files"]["cost.json"],
        coverage_sha256=data.file_hash(OUT / "coverage.json"),
    )
    path = OUT / "result.json"
    raw = data.dump(result) + b"\n"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Existing accounting differs")
    if not path.exists():
        path.write_bytes(raw)
    return result["all"]


def summarize(rows):
    outcomes = Counter((r["context_whole"], r["relay_whole"]) for r in rows)
    return dict(
        n=len(rows),
        pictured_whole=sum(r["context_whole"] for r in rows),
        relay_whole=sum(r["relay_whole"] for r in rows),
        both=outcomes[True, True],
        relay_gains=outcomes[False, True],
        relay_losses=outcomes[True, False],
        neither=outcomes[False, False],
        metrics={key: compare(rows, key) for key in METRICS},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--relay-sha256", required=True)
    p.add_argument("--assessment-sha256", required=True)
    args = p.parse_args()
    print(json.dumps(score(args.relay_sha256, args.assessment_sha256)))
