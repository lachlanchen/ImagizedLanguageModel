"""Compare the two prospectively matched sentence editors from verified development scores."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"


def paired(rows, measure):
    changes = Counter((measure(a), measure(b)) for a, b in rows)
    return dict(
        both=changes[True, True],
        gain=changes[False, True],
        loss=changes[True, False],
        neither=changes[False, False],
        net=changes[False, True] - changes[True, False],
    )


def compare(first, second):
    rows = list(zip(first["cases"], second["cases"], strict=True))
    for a, b in rows:
        for field in (
            "id",
            "source_sha256",
            "all_feasible_change",
            "accepts_identity",
            "status",
        ):
            if a[field] != b[field]:
                raise ValueError(f"Different {field} in compared rows")
        if a["sequence_sha256"].get("identity") != b["sequence_sha256"].get("identity"):
            raise ValueError("Identity control differs")
        if [v["text_sha256"] for v in a["targets"]] != [
            v["text_sha256"] for v in b["targets"]
        ]:
            raise ValueError("Reference targets differ")
    reports = {}
    for name, cohort in (
        ("all", rows),
        (
            "all_feasible_targets_require_change",
            [(a, b) for a, b in rows if a["all_feasible_change"]],
        ),
    ):
        reports[name] = dict(
            items=len(cohort),
            whole_answer=paired(cohort, lambda r: r["exact"]["trained"]),
            reachable=paired(cohort, lambda r: bool(r["reachable"])),
            changed_decision=sum(
                a["sequence_sha256"].get("trained")
                != b["sequence_sha256"].get("trained")
                for a, b in cohort
            ),
            changed_inventory=sum(
                a.get("candidate_set_sha256") != b.get("candidate_set_sha256")
                for a, b in cohort
            ),
            stages=[dict(Counter(pair[i]["stage"] for pair in cohort)) for i in (0, 1)],
        )
    net = reports["all"]["whole_answer"]["net"]
    changed = reports["all_feasible_targets_require_change"]["whole_answer"]
    return dict(
        panels=reports,
        qualifies=(
            len(rows) == 256 and net >= 10 and changed["gain"] > changed["loss"]
        ),
    )


def main():
    names = ("standalone_reviewed_sentence", "standalone_full_title")
    blobs = [(EVIDENCE / n / "score.json").read_bytes() for n in names]
    result = compare(*(json.loads(blob) for blob in blobs))
    result["score_sha256"] = {
        n: sha256(blob).hexdigest() for n, blob in zip(names, blobs, strict=True)
    }
    path = EVIDENCE / names[1] / "alignment_comparison.json"
    with path.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result["panels"]))


if __name__ == "__main__":
    main()
