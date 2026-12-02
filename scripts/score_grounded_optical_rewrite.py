"""Join masked readings with the fixed coverage and change-selected optical panels."""

import json
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/grounded_optical_rewrite"
RESULT = ROOT / "references/evidence/grounded_optical_rewrite"


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    dest = RESULT / "assessment.json"
    if dest.exists():
        raise FileExistsError(dest)
    raw = read(RESULT / "result.json")
    blind = read(WORK / "blind.json")
    reviewers = read(RESULT / "masked_readings.json")
    assert (
        checksum(WORK / "blind.json")
        == raw["artifacts"]["blind.json"]
        == reviewers["source"]
    )
    assert checksum(WORK / "ledger.json") == raw["artifacts"]["ledger.json"]
    rows = {r["case"]: r for r in read(WORK / "ledger.json")}
    scores = reviewers["grades"]
    expected = {
        identifier
        for items in blind.values()
        for q in items
        for identifier in q["choices"]
    }
    assert set(scores) == expected
    for g in scores.values():
        assert all(type(g[k]) is bool for k in ("faithful", "grammatical", "reworded"))

    def grade(row, arm):
        return scores[row["arms"][arm]["id"]]

    def qualified(row, arm):
        g = grade(row, arm)
        return g["faithful"] and g["grammatical"]

    evaluations = {}
    for name in ["encyclopedia_changed", "encyclopedia_unselected"]:
        panel = [rows[q["case"]] for q in blind[name]]
        evaluations[name] = dict(
            n=len(panel),
            changed=sum(r["changed"] for r in panel),
            faithful=sum(grade(r, "rewrite")["faithful"] for r in panel),
            grammatical=sum(grade(r, "rewrite")["grammatical"] for r in panel),
            faithful_grammatical_reworded=sum(
                qualified(r, "rewrite") and grade(r, "rewrite")["reworded"]
                for r in panel
            ),
        )
    etym = {
        a: dict(pages=0, pairs=0, pairs_reworded=0) for a in ("contextual", "rewrite")
    }
    families = {}
    for q in blind["etymology"]:
        families.setdefault(q["head"], []).append(rows[q["case"]])
    for arm, counts in etym.items():
        for pair in families.values():
            assert len(pair) == 2
            decisions = [qualified(r, arm) for r in pair]
            counts["pages"] += sum(decisions)
            counts["pairs"] += all(decisions)
            counts["pairs_reworded"] += all(decisions) and any(
                r["changed"] and arm == "rewrite" and grade(r, arm)["reworded"]
                for r in pair
            )
    changed = evaluations["encyclopedia_changed"]
    result = dict(
        panels=evaluations,
        etymology=etym,
        coverage=raw["coverage"],
        passed=raw["coverage"] >= 0.05
        and changed["n"] > 0
        and changed["faithful_grammatical_reworded"] >= 0.8 * changed["n"]
        and etym["rewrite"]["pairs_reworded"] >= 1,
        review=checksum(RESULT / "masked_readings.json"),
        run=checksum(RESULT / "result.json"),
    )
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
