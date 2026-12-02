"""Recount stopped replies and complete counterfactual pairs after masked assessment."""

import json
from hashlib import sha256
from zipfile import ZipFile
from scripts.paired_visual_reasons import ARCHIVE, RESULT
from scripts.natural_reason_data import digest
from scripts.test_natural_reason_writer import store


def score():
    out = RESULT / "result.json"
    if out.exists():
        raise FileExistsError(out)
    ledger = json.loads((RESULT / "outputs.json").read_text())
    assert (
        digest(ARCHIVE) == ledger["archive"]
        and digest(RESULT / "blind.json") == ledger["review"]
    )
    blind = json.loads((RESULT / "blind.json").read_text())
    ids = {k for q in blind for k in q["choices"]}
    reports = {}
    for reviewer in ("first", "second"):
        grades = json.loads((RESULT / (reviewer + "_assessment.json")).read_text())
        assert grades["source"] == ledger["review"] and set(grades["grades"]) == ids
        for grade in grades["grades"].values():
            assert type(grade["complete"]) is bool and type(grade["fact"]) is bool
            assert not grade["complete"] or grade["fact"]
        reports[reviewer] = grades["grades"]
    measures = {}
    for reviewer, grades in reports.items():
        arms = {}
        for arm in ("ordinary", "paired", "crop", "quotation"):
            rows = [r for r in ledger["entries"] if r["arm"] == arm]
            pairs = {}
            with ZipFile(ARCHIVE) as z:
                for r in rows:
                    assert sha256(z.read(r["member"])).hexdigest() == r["png"]
                    pairs.setdefault(r["case"], {})[r["version"]] = r
            assert len(rows) == 16 and len(pairs) == 8

            def complete(r):
                return grades[r["id"]]["complete"] and r["stopped"]

            complete_pairs = [
                list(pair.values())
                for pair in pairs.values()
                if complete(pair["original"]) and complete(pair["edited"])
            ]
            arms[arm] = dict(
                pages=sum(complete(r) for r in rows),
                facts=sum(grades[r["id"]]["fact"] for r in rows),
                pairs=len(complete_pairs),
                reworded_pairs=sum(
                    any(not r["contiguous"] for r in p) for p in complete_pairs
                ),
                changed=sum(
                    p["original"]["png"] != p["edited"]["png"] for p in pairs.values()
                ),
                contiguous=sum(r["contiguous"] for r in rows),
                stops=sum(r["stopped"] for r in rows),
                reference_reachable=sum(
                    r["unreachable_reference_words"] == 0 for r in rows
                ),
            )
        measures[reviewer] = arms
    first = measures["first"]
    result = dict(
        measures=measures,
        grades=len(ids),
        archive=ledger["archive"],
        agrees=sum(
            reports["first"][k]["complete"] == reports["second"][k]["complete"]
            for k in ids
        ),
        qualifies=first["paired"]["pairs"] >= 4
        and first["paired"]["reworded_pairs"] >= 2
        and first["paired"]["pairs"] > first["ordinary"]["pairs"],
    )
    store(out, result)
    return result


if __name__ == "__main__":
    print(json.dumps(score(), indent=2))
