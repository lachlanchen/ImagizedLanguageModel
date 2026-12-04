"""Recount the coverage and errors of fixed marginal-probability display thresholds."""

import argparse
from collections import defaultdict
import json

from scripts.account_tla_open_form_qwen import ASSESS, PUBLIC, data, load

THRESHOLDS = (0, 0.10, 0.25, 0.50, 0.75, 0.90)
MODES = ("backoff", "bag", "nearest")
OUTPUT = ASSESS.parent / "tla_open_form_confidence.json"


def tally(rows):
    output = []
    for cutoff in THRESHOLDS:
        accepted = [correct for mass, correct in rows if mass >= cutoff]
        hits = sum(accepted)
        output.append(
            dict(
                threshold=cutoff,
                shown=len(accepted),
                correct=hits,
                wrong=len(accepted) - hits,
                withheld=len(rows) - len(accepted),
                precision=hits / len(accepted) if accepted else None,
            )
        )
    return output


def score(native_sha, grade_sha):
    native = load(PUBLIC / "freeze.json", native_sha)
    grades = load(ASSESS / "result.json", grade_sha)
    if (
        grades["freeze_sha256"] != native_sha
        or data.file_hash(ASSESS / "scores.jsonl.gz")
        != grades["files"]["scores.jsonl.gz"]
    ):
        raise ValueError("Changed assessed ledger")
    gold = {r["id"]: r for r in data.records(ASSESS / "scores.jsonl.gz") if r["oov"]}
    summary = {}
    for split in ("dev", "test"):
        mode_rows = defaultdict(list)
        name = split + ".emissions.jsonl.gz"
        if data.file_hash(PUBLIC / name) != native["files"][name]:
            raise ValueError("Native word ledger changed")
        for line in data.records(PUBLIC / name):
            for w in line["words"]:
                if not w["oov"]:
                    continue
                score = gold.pop(w["id"])
                if (score["focal_png"], score["source"]) != (
                    w["focal_png"],
                    line["source"],
                ):
                    raise ValueError("Different source or word")
                for mode in MODES:
                    a = w["arms"][mode]
                    lemma, mass = a["marginals"]["lemma_id"][0]
                    correct = lemma == score["gold"]["lemma_id"]
                    if (lemma, mass) != (
                        a["predicted"]["lemma_id"],
                        a["confidence"]["lemma_id"],
                    ) or correct != score["arms"][mode]["hits"]["lemma_id"]:
                        raise ValueError("Different confidence or winner")
                    mode_rows[mode].append((mass, correct))
        summary[split] = {mode: tally(mode_rows[mode]) for mode in MODES}
    if gold:
        raise ValueError("Unjoined unseen words")
    receipt = dict(
        native_sha256=native_sha,
        assessment_sha256=grade_sha,
        protocol_sha256=data.file_hash(
            data.ROOT / "references/tla_open_form_confidence_protocol.md"
        ),
        script_sha256=data.file_hash(__file__),
        splits=summary,
    )
    payload = data.dump(receipt) + b"\n"
    if OUTPUT.exists() and OUTPUT.read_bytes() != payload:
        raise ValueError("Existing confidence census differs")
    OUTPUT.write_bytes(payload)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha256", required=True)
    p.add_argument("--assessment-sha256", required=True)
    a = p.parse_args()
    print(json.dumps(score(a.native_sha256, a.assessment_sha256)["splits"]))
