"""Assess coverage, paired utility and transfer for the frozen visual edit decisions."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

from scripts.test_contextual_optical_edit import (
    ARMS,
    RESULT,
    WORK,
    file_hash,
    read,
    pinned,
    write_json,
)


def panels():
    run = read(RESULT / "emissions.json")
    pinned(WORK / "blind.json", run["files"]["blind.json"])
    questions = read(WORK / "blind.json")
    wiki = [q for q in questions if q["case"].startswith("wiki/")]
    etym = [q for q in questions if q["case"].startswith("etym/")]
    assert len(wiki) == run["reviewed_wiki"] and len(etym) == 16
    shards = [wiki[: len(wiki) // 2] + etym[:8], wiki[len(wiki) // 2 :] + etym[8:]]
    for i, qs in enumerate(shards):
        path = WORK / f"masked-{i+1}.json"
        if path.exists() and read(path) != qs:
            raise ValueError("Existing masked shard differs")
        write_json(path, qs)


def score():
    dest = RESULT / "assessment.json"
    if dest.exists():
        raise FileExistsError(dest)
    run = read(RESULT / "emissions.json")
    for name, h in run["files"].items():
        pinned(WORK / name, h)
    all_grades = {}
    for i in [1, 2]:
        panel = WORK / f"masked-{i}.json"
        rev = read(RESULT / f"reading-{i}.json")
        pinned(panel, rev["source"])
        ids = {k for q in read(panel) for k in q["choices"]}
        assert set(rev["grades"]) == ids and not (ids & set(all_grades))
        for g in rev["grades"].values():
            assert all(
                type(g[k]) is bool
                for k in ("faithful", "grammatical", "reworded", "damaged")
            )
            assert not g["damaged"] or not (g["faithful"] and g["grammatical"])
        all_grades.update(rev["grades"])
    qs = read(WORK / "blind.json")
    assert set(all_grades) == {k for q in qs for k in q["choices"]}
    rows = {r["case"]: r["arms"] for r in read(WORK / "ledger.json")}
    with ZipFile(WORK / "emissions.zip") as z:
        for arms in rows.values():
            for r in arms.values():
                assert sha256(z.read(r["member"])).hexdigest() == r["png"]

    def values(arm):
        g = all_grades[arm["id"]]
        full = g["faithful"] and g["grammatical"]
        useful = bool(full and g["reworded"] and arm["changed"])
        damage = bool(arm["changed"] and g["damaged"])
        return full, useful, damage

    wiki = [q["case"] for q in qs if q["case"].startswith("wiki/")]
    etym = sorted(
        {q["case"].rsplit("/", 1)[0] for q in qs if q["case"].startswith("etym/")}
    )
    stats = {}
    for a in ARMS:
        panel = [values(rows[k][a]) for k in wiki]
        base = [values(rows[k]["always"]) for k in wiki]
        useful = sum(g for _, g, _ in panel)
        damaging = sum(d for _, _, d in panel)
        families = [
            [values(rows[f"{k}/{v}"][a]) for v in ("original", "edited")] for k in etym
        ]
        stats[a] = dict(
            changed_all=run["changed"][a],
            changed_reviewed=sum(rows[k][a]["changed"] for k in wiki),
            full_reviewed=sum(f for f, _, _ in panel),
            useful=useful,
            damaging=damaging,
            utility=useful - damaging,
            good_retained=sum(
                ref[1] and cur[1] for ref, cur in zip(base, panel, strict=True)
            ),
            harm_avoided=sum(
                ref[2] and not cur[2] for ref, cur in zip(base, panel, strict=True)
            ),
            etymology_pages=sum(r[0] for pair in families for r in pair),
            etymology_pairs=sum(all(r[0] for r in pair) for pair in families),
            etymology_reworded_pairs=sum(
                all(r[0] for r in pair) and any(r[1] for r in pair) for pair in families
            ),
        )
    ctx = stats["context"]
    baseline = stats["always"]
    rule = stats["rule"]
    gates = dict(
        gain=ctx["utility"] >= baseline["utility"] + 4,
        context=ctx["utility"] > rule["utility"],
        retain=3 * ctx["good_retained"] >= 2 * baseline["useful"],
        coverage=2 * ctx["changed_all"] >= baseline["changed_all"],
        etymology=ctx["etymology_pairs"] >= 7 and ctx["etymology_reworded_pairs"] >= 1,
    )
    result = dict(
        held=run["n"],
        wiki=len(wiki),
        etym=len(etym),
        grades=len(all_grades),
        arms=stats,
        gates=gates,
        passed=all(gates.values()),
        source=file_hash(RESULT / "emissions.json"),
        reviews=[file_hash(RESULT / f"reading-{i}.json") for i in [1, 2]],
    )
    write_json(dest, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["panels", "score"])
    (panels if parser.parse_args().task == "panels" else score)()
