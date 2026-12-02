"""Publish grammar and factual supervision keyed to native families in the optical corpus."""

import argparse
from collections import Counter
import json

from scripts.review_span_choices import (
    EARLIER,
    PUBLIC,
    ROOT,
    corpus,
    read,
    read_reviews,
)
from scripts.train_discourse_twins import digest

OUT = ROOT / "datasets/visual_split_alternatives/reviewed_axes.jsonl"


def records():
    inputs, _ = corpus()
    first = read(EARLIER / "preparation.json")["selected"]
    previous = {}
    for name, h in read(EARLIER / "frozen_reviews.json").items():
        if digest(EARLIER / name) != h:
            raise ValueError("Previous training reviews changed")
        previous[name] = {r["id"]: r for r in read(EARLIER / name)}
    masked = {r["family"]: {k: v["id"] for k, v in r["choices"].items()} for r in first}
    new = {r["family"]: r["choices"] for r in read(PUBLIC / "training_choices.json")}
    if masked.keys() & new.keys():
        raise ValueError("Training assessments overlap")
    now = read_reviews("training")
    for row in inputs:
        family = row["family"]
        if family in new:
            mapping, readers = new[family], now
        elif family in masked:
            mapping, readers = masked[family], list(previous.values())
        else:
            continue
        ratings = {}
        for arm, label in mapping.items():
            g, m = (
                [bool(reader[label][axis]) for reader in readers]
                for axis in ("grammar", "meaning")
            )
            ratings[arm] = dict(
                id=label, grammar=sum(g), meaning=sum(m), accepted=all(g) and all(m)
            )
        preferred = [a for a, r in ratings.items() if r["accepted"]]
        if row["accepted"] is not None and set(preferred) != set(row["accepted"]):
            raise ValueError("Earlier verdicts differ from the archived native corpus")
        yield dict(
            family=family,
            votes_per_axis=2,
            answers=ratings,
            accepted=preferred,
            reachable=row["reachable"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    options = p.parse_args()
    rows = list(records())
    if len(rows) != 72 or len({r["family"] for r in rows}) != 72:
        raise ValueError("Incomplete supervision")
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    if options.check:
        if OUT.read_text() != data:
            raise ValueError("Export differs from reviewer receipts")
    else:
        with OUT.open("x") as f:
            f.write(data)
    counts = Counter()
    for r in rows:
        chosen = r["accepted"]
        counts[{0: "neither", 1: "single", 2: "both"}[len(chosen)]] += 1
        if len(chosen) == 1:
            a = chosen[0]
            counts[a] += 1
            counts["winner_writable"] += r["reachable"][a]
            counts["both_writable"] += all(r["reachable"].values())
    print(json.dumps(counts))
