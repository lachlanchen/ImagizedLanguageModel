"""Verify the private lookup against addressed original cells and both FIT projections."""

import json
import os
import sqlite3
from hashlib import sha256
from pathlib import Path

from scripts.audit_derivative_fit_book_overlap import GRAPH
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as inner
from scripts.etym import derivative_book_affixes as bank

PIN = "0b1f033bdd6bdf377b0b874fed60ba31d56fd7f637e8cdd7bf5247e759d3201b"


def main():
    old.check(len(os.sched_getaffinity(0)) == 1, "Expected one CPU")
    frozen = old.read(bank.RECEIPT, PIN)
    reader = bank.load(PIN)
    for invalid in ("", "less", "less-", "--less", "-LESS", " -less", "-less-", None):
        old.check(reader.lookup(invalid) == (), "Lookup changed the signed key")
    original = {r["affix"]: r for r in frozen["review"] if r["source_locator"]}
    source_file = next(iter(original.values()))["source_locator"]["file"]
    raw = (GRAPH.parent.parent / source_file).read_bytes()
    old.check(
        sha256(raw).hexdigest() == frozen["shelf_files"][source_file],
        "Original Jin table changed",
    )
    lines = raw.splitlines()
    for key, meta in original.items():
        records = reader.lookup(key)
        old.check(
            len(records) == 1 and reader.lookup(key, fit_groups=()) == (),
            "Unexpected number of senses",
        )
        rec = records[0]
        loc = meta["source_locator"]
        row = json.loads(lines[loc["line"] - 1])
        piece = row["cells"][loc["cell"]][loc["start"] : loc["end"]]
        old.check(
            row["id"] == loc["entry"]
            and row["source_page"] == loc["page"]
            and piece == rec["wording"]
            and sha256(piece.encode()).hexdigest() == meta["original_wording_sha256"],
            "Addressed private source wording differs",
        )
        old.check(
            "graph_wording" not in rec and "matches" not in rec,
            "Graph-only wording escaped lookup",
        )
    summary = {}
    for name, rows in (("original_fit", old.train()), ("writer_fit", inner.train())):
        rows = [
            {k: r[k] for k in ("id", "base", "head", "group", "affix")} for r in rows
        ]
        groups = {r["group"] for r in rows}
        # Query only with the exact stored FIT fields. Check base and affix roles independently.
        keys = {r["affix"] for r in rows}
        keys = {k for k in keys if reader.lookup(k, fit_groups=groups)}
        hits = [r for r in rows if r["affix"] in keys]
        expect = frozen[name]["original"]
        old.check(
            (len(keys), len(hits), len({r["group"] for r in hits}))
            == (expect["queried_keys"], expect["rows"], expect["families"]),
            "Request join differs",
        )
        attached = set()
        for base in {r["base"] for r in rows}:
            for sense in reader.for_base(base, fit_groups=groups):
                for path in sense["paths"]:
                    old.check(
                        path["term"] == base
                        and all(
                            "base" in a["roles"] and a["group"] in groups
                            for a in path["fit"]
                        ),
                        "Wrong base role or family",
                    )
                    attached.add((base, sense["affix"]))
        with sqlite3.connect(GRAPH.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            graph_terms = {
                r[0] for r in db.execute("SELECT text FROM terms WHERE language='en'")
            }
        old.check(
            all(b in graph_terms for b, _ in attached), "Base lacks an English term ID"
        )
        count = sum((r["base"], r["affix"]) in attached for r in rows)
        old.check(
            count == frozen[name]["exact_supplied_affix_also_on_base"],
            "Attached-base coverage differs",
        )
        summary[name] = dict(
            keys=len(keys),
            rows=len(hits),
            families=expect["families"],
            distinct_base_affix_links=len(attached),
            base_has_supplied_affix=count,
        )
    result = dict(
        coverage_sha256=PIN,
        verified_original_cells=len(original),
        invalid_key_checks=8,
        lookup=summary,
        code_sha256=old.sha(Path(__file__)),
    )
    (bank.PUBLIC / "verification.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    print(old.sha(bank.PUBLIC / "verification.json"))


if __name__ == "__main__":
    main()
