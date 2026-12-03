"""Authenticate the masked ballot before joining each card to its frozen source and arm."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import duan_program_panel as panel
from scripts.etym import prepare_duan_commentary as data


def require(value, message):
    if not value:
        raise ValueError(message)


def tally(ballot_path, expected):
    require(data.hashfile(ballot_path) == expected, "Wrong external ballot digest")
    blind = panel.HOME_DIR / "blind"
    packet = json.loads((blind / "packet.json").read_bytes())
    ballot = json.loads(ballot_path.read_bytes())
    key = json.loads((panel.PRIVATE / "assignment/key.json").read_bytes())
    require(
        ballot["packet_sha256"]
        == key["packet_sha256"]
        == data.hashfile(blind / "packet.json"),
        "Wrong masked packet",
    )
    require(
        data.hashfile(blind / "images.zip") == packet["images_sha256"],
        "Changed panel images",
    )
    require(
        ballot.get("reviewer") and ballot.get("familiarity"),
        "Missing authorship or familiarity",
    )
    work = data.ROOT / "artifacts/duan_spelling_program/emission"
    require(
        key["freeze"] == data.hashfile(work / "freeze.json"), "Changed source freeze"
    )
    cases = {
        r["id"]: r for r in json.loads((work / "emissions.json").read_bytes())["cases"]
    }
    cards = {c["id"]: c for c in packet["cards"]}
    votes = {v["id"]: v for v in ballot["votes"]}
    require(
        len(votes) == len(ballot["votes"]) == len(packet["cards"]) == 144
        and cards.keys() == votes.keys() == key["mapping"].keys(),
        "Incomplete or duplicate ballot",
    )
    joined = defaultdict(dict)
    repeated = defaultdict(list)
    with ZipFile(blind / "images.zip") as z:
        from hashlib import sha256

        for n in z.namelist():
            require(sha256(z.read(n)).hexdigest() + ".png" == n, "Invalid masked image")
    for opaque, c in cards.items():
        ident, arm = (key["mapping"][opaque][k] for k in ("id", "arm"))
        row = cases[ident]
        inputs = (row["source"], row["field"], row["arms"][arm]["png"])
        require(
            tuple(c[k] for k in ("lemma_png", "original_spelling_png", "answer_png"))
            == tuple(k + ".png" for k in inputs),
            "Mismatched masked inputs or answer",
        )
        v = votes[opaque]
        require(
            all(type(v.get(k)) is bool for k in panel.RUBRIC)
            and bool(v["reason"].strip()),
            "Invalid vote",
        )
        require(arm not in joined[ident], "Duplicated arm")
        joined[ident][arm] = v
        repeated[(ident, c["answer_png"])].append(v)
    require(
        set(joined) == set(panel.reserve())
        and all(set(arms) == set(panel.ARMS) for arms in joined.values()),
        "Wrong reserved panel roster",
    )
    counts = {
        arm: {k: sum(arms[arm][k] for arms in joined.values()) for k in panel.RUBRIC}
        for arm in panel.ARMS
    }
    pairs = {}
    for arm in panel.ARMS[1:]:
        pairs[arm] = {}
        for k in panel.RUBRIC:
            tab = Counter((r["learned"][k], r[arm][k]) for r in joined.values())
            pairs[arm][k] = dict(
                both=tab[1, 1],
                learned_only=tab[1, 0],
                control_only=tab[0, 1],
                neither=tab[0, 0],
            )
    duplicate = [p for group in repeated.values() for p in combinations(group, 2)]
    result = dict(
        ballot_sha256=expected,
        packet_sha256=key["packet_sha256"],
        freeze=key["freeze"],
        reviewer=ballot["reviewer"],
        familiarity=ballot["familiarity"],
        cards=len(cards),
        clauses=len(joined),
        distinct_source_answers=len(repeated),
        duplicate_pairs=len(duplicate),
        duplicate_disagreements={
            k: sum(a[k] != b[k] for a, b in duplicate) for k in panel.RUBRIC
        },
        criterion=panel.RUBRIC,
        counts=counts,
        learned_comparisons=pairs,
    )
    for name, payload in (("reading.json", result), ("review_key.json", key)):
        path = panel.HOME_DIR / name
        if path.exists():
            require(json.loads(path.read_bytes()) == payload, "Sealed reading differs")
        else:
            panel.write(path, payload)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ballot", type=Path, required=True)
    parser.add_argument("--ballot-sha256", required=True)
    args = parser.parse_args()
    result = tally(args.ballot, args.ballot_sha256)
    print(json.dumps(result["counts"], indent=2))
