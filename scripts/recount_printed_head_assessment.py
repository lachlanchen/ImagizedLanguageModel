"""Recount exact book grades directly from the original source and prediction ledgers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_printed_head_assessment import BOOKS, EVIDENCE, OUT, SRC
from scripts.reserve_visual_derivative_assessment import SPLITS, file_sha, read_rows
from scripts.score_printed_head_reading import ARMS, CANONICAL, CANONICAL_SHA, NATIVE


def recount(result_pin):
    require(file_sha(OUT / "result.json") == result_pin, "Wrong assessment result")
    result = read(OUT / "result.json")
    for f, d in result["files"].items():
        require(file_sha(OUT / f) == d, "Changed assessed file")
    require(
        file_sha(OUT / "reservation.json") == result["reservation"],
        "Enrollment changed",
    )
    reservation = read(OUT / "reservation.json")
    require(
        file_sha(NATIVE / "freeze.json") == result["native"]
        and file_sha(CANONICAL) == CANONICAL_SHA,
        "Changed native or canonical release",
    )
    require(
        file_sha(NATIVE / "emissions.jsonl.gz")
        == read(NATIVE / "freeze.json")["files"]["emissions.jsonl.gz"],
        "Emissions changed",
    )
    require(
        file_sha(SRC / "preparation.json") == reservation["preparation_sha256"],
        "Source receipt changed",
    )
    prior = {r["id"]: r for r in read_rows(CANONICAL)}
    emitted = {r["id"]: r["arms"] for r in read_rows(NATIVE / "emissions.jsonl.gz")}
    grade = {(r["id"], r["book"]): r for r in read_rows(OUT / "rows.jsonl.gz")}
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE cases(fold, id, fam, book, priority INTEGER, seen INTEGER, arm, head INTEGER, pair INTEGER, whole INTEGER)"
    )
    examples = 0
    for split in SPLITS:
        name = split + ".sources.jsonl.gz"
        require(
            file_sha(SRC / name) == reservation["source_hashes"][split],
            "Changed original source roster",
        )
        for row in read_rows(SRC / name):
            i = row["id"]
            gold = prior[i]
            books = [b for b in BOOKS if row["books"][b]["png"] is not None]
            seen = row["exposure"]["real_train"] or row["exposure"]["synthetic_train"]
            for b in books:
                s = row["books"][b]["png"]
                scored = grade.pop((i, b))
                require(
                    scored["source"] == s
                    and scored["priority"] == (b == books[0])
                    and scored["seen"] == seen,
                    "Address mismatch",
                )
                examples += 1
                for arm in ARMS:
                    if arm.startswith("canonical_"):
                        out = dict(
                            gold["arms"][arm.removeprefix("canonical_")],
                            head=row["head"],
                        )
                    else:
                        out = emitted[s][arm]
                    head = out["head"] == row["head"]
                    pair = (out["base"], out["affix"]) == (gold["base"], gold["affix"])
                    whole = head and pair
                    require(
                        (head, pair, whole)
                        == tuple(
                            scored["arms"][arm][k]
                            for k in ("head_hit", "pair_hit", "all_hit")
                        ),
                        "Individual grade mismatch",
                    )
                    db.execute(
                        "INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            split,
                            i,
                            row["group"],
                            b,
                            b == books[0],
                            seen,
                            arm,
                            head,
                            pair,
                            whole,
                        ),
                    )
    require(not grade, "Unaccounted assessment rows")
    counts = defaultdict(dict)
    tables = read(OUT / "tables.json")
    for split in SPLITS:
        for bucket in ("all_books", "priority", *BOOKS):
            for cohort in ("all", "optical_unseen", "optical_seen"):
                condition = ["fold=?"]
                args = [split]
                if bucket == "priority":
                    condition.append("priority=1")
                elif bucket in BOOKS:
                    condition.append("book=?")
                    args.append(bucket)
                if cohort != "all":
                    condition.append("seen=?")
                    args.append(cohort == "optical_seen")
                q = (
                    """SELECT arm,COUNT(*),COUNT(DISTINCT fam),SUM(head),SUM(pair),SUM(whole)
                     FROM cases WHERE """
                    + " AND ".join(condition)
                    + " GROUP BY arm"
                )
                got = {r[0]: r[1:] for r in db.execute(q, args)}
                table = tables[split]["tables"][bucket][cohort]
                for a in ARMS:
                    hits = table["arms"][a]["hits"]
                    require(
                        got.get(a, (0,) * 5)
                        == (
                            table["counts"]["observations"],
                            table["counts"]["families"],
                            hits["head_hit"],
                            hits["pair_hit"],
                            hits["all_hit"],
                        ),
                        "Aggregate mismatch",
                    )
                if cohort == "optical_unseen" and bucket == "priority":
                    counts[split] = {a: got.get(a, (0,) * 5) for a in ARMS}
    receipt = dict(
        result_sha256=result_pin,
        observation_rows=examples,
        checked_grades=examples * len(ARMS),
        priority_optically_unseen=counts,
        columns=["observations", "families", "head", "pair", "all"],
        script_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "recount.json", encode(receipt))
    print(file_sha(OUT / "recount.json"), json.dumps(dict(counts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_sha256")
    recount(parser.parse_args().result_sha256)
