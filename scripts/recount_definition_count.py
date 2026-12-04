"""Rejoin both original masked ballots to the frozen internal count-writer answers."""

import argparse
from collections import Counter
from pathlib import Path

from scripts.assess_definition_count import ARMS, NATIVE, OUT, ROLES
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_visual_derivative_assessment import SPLITS, file_sha, read_rows


def recount(pin):
    require(file_sha(OUT / "result.json") == pin, "Result seal changed")
    result = read(OUT / "result.json")
    for name, digest in result["files"].items():
        require(file_sha(OUT / name) == digest, "Grade file changed: " + name)
    require(
        file_sha(NATIVE / "freeze.json") == result["native"], "Native release changed"
    )
    native = read(NATIVE / "freeze.json")
    cases = {}
    for s in SPLITS:
        name = s + ".emissions.jsonl.gz"
        require(
            file_sha(NATIVE / name) == native["files"][name],
            "Native raw ledger changed",
        )
        for r in read_rows(NATIVE / name):
            require(r["id"] not in cases, "Repeated native recipient")
            cases[r["id"]] = (s, r)
    ledger = {
        (j["reviewer"], j["id"], j["arm"]): j
        for j in read_rows(OUT / "judgments.jsonl.gz")
    }
    recount = {}
    for role in ROLES:
        path = OUT / role
        ballot = read(path / "ballot.json")
        packet = read(path / "packet.json")
        require(
            file_sha(path / "ballot.json") == result["reviewers"][role]["ballot"]
            and file_sha(path / "packet.json") == ballot["packet_sha256"],
            "Original ballot changed",
        )
        answers = {
            (c["source_png"], c["answer_png"]): (c, v)
            for c, v in zip(packet["cards"], ballot["votes"], strict=True)
        }
        require(len(answers) == len(packet["cards"]), "Duplicate visible answers")
        spent = set()
        primary = {}
        for s in SPLITS:
            counts = {a: Counter() for a in ARMS}
            grades = {}
            for sid, (split, r) in cases.items():
                if split != s:
                    continue
                for a in ARMS:
                    v = r["arms"][a]
                    address = (r["source"], v["png"])
                    c, g = answers[address]
                    spent.add(address)
                    scored = ledger.pop((role, sid, a))
                    whole = bool(
                        g["fidelity"] == "whole" and v["stop"] == "eos" and v["text"]
                    )
                    require(
                        c["id"] == g["id"] == scored["card"]
                        and v["text"] == c["answer"]
                        and g["fidelity"] == scored["fidelity"]
                        and whole == scored["stopped_whole"],
                        "Restored grade differs",
                    )
                    grades[sid, a] = whole
                    counts[a][g["fidelity"]] += 1
                    counts[a]["stopped_whole"] += int(whole)
            summary = result["reviewers"][role]["splits"][s]
            for a in ARMS:
                declared = summary["arms"][a]
                require(
                    counts[a]["stopped_whole"] == declared["stopped_whole"]
                    and all(
                        counts[a][k] == declared["visible"].get(k, 0)
                        for k in ("whole", "partial", "none", "ungradable")
                    ),
                    "Wrong visible or stopped count",
                )
                if a == "ordered":
                    continue
                pairs = Counter(
                    (grades[i, "ordered"], grades[i, a])
                    for i, (split, _) in cases.items()
                    if split == s
                )
                for label, xy in (
                    ("both", (True, True)),
                    ("gain", (True, False)),
                    ("loss", (False, True)),
                    ("neither", (False, False)),
                ):
                    require(
                        pairs[xy] == summary["paired"][a][label], "Wrong paired count"
                    )
            primary[s] = {a: counts[a]["stopped_whole"] for a in ARMS}
        require(spent == set(answers), "Uncounted anonymous answer")
        recount[role] = primary
    require(not ledger, "Uncounted scored vote")
    receipt = dict(
        result=pin,
        native=result["native"],
        stopped_whole=recount,
        joined_votes=len(cases) * len(ARMS) * len(ROLES),
        script_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "recount.json", encode(receipt))
    print(file_sha(OUT / "recount.json"), recount)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_sha256")
    recount(p.parse_args().result_sha256)
