"""Prepare example-specific, blind reviews for the learned optical span chooser."""

from hashlib import sha256
import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from scripts.find_authored_split_pairs import WORK as JOIN_WORK
from scripts.natural_reason_data import runs
from scripts.qualify_authored_splits import ARMS, JOIN, PUBLIC as EARLIER, read
from scripts.train_discourse_twins import ROOT, digest, save_json

PUBLIC = ROOT / "references/evidence/reviewed_span_choice"
CORPUS = ROOT / "datasets/visual_split_alternatives/pictured_alternatives.zip"
PROTOCOL = ROOT / "references/reviewed_span_choice_protocol.md"


def review_id(family, label):
    return sha256(f"reviewed-span|{family}|{label}".encode()).hexdigest()[:20]


def corpus():
    if digest(CORPUS) != read(EARLIER / "writer_integration.json")["archive_sha256"]:
        raise ValueError("Optical release changed")
    with ZipFile(CORPUS) as z:
        rows = list(map(json.loads, z.read("rows.jsonl").splitlines()))
        palette = np.load(BytesIO(z.read("glyphs.npy")), allow_pickle=False)
    return rows, [tile.tobytes() for tile in palette]


def prepare():
    if (PUBLIC / "training_panel.json").exists():
        raise FileExistsError("Training panel already prepared")
    rows, tiles = corpus()
    originals = JOIN_WORK / "pairs.jsonl"
    if digest(originals) != read(JOIN)["local_manifest_sha256"]:
        raise ValueError("Training sources changed")
    text = {
        r["family"]: r
        for r in map(json.loads, originals.read_bytes().splitlines())
        if r["same_ink"] and r["different_answer"]
    }
    panel, mapping = [], []
    for row in rows[24:72]:
        family = row["family"]
        r = text[family]

        def decode(words):
            return [b"".join(tiles[k] for k in w) for w in words]

        if row["accepted"] is not None or runs(r["original"]) != decode(row["source"]):
            raise ValueError("Training source is already assessed or differs optically")
        choices = {}
        for arm in ARMS:
            label = review_id(family, arm)
            if [runs(s) for s in r[arm]] != [decode(g) for g in row[arm]]:
                raise ValueError("Candidate readback differs from its original ink")
            panel.append(
                dict(id=label, source=r["original"], answer=[s.strip() for s in r[arm]])
            )
            choices[arm] = label
        mapping.append(dict(family=family, choices=choices))
    PUBLIC.mkdir(parents=True, exist_ok=True)
    save_json(PUBLIC / "training_choices.json", mapping)
    save_json(PUBLIC / "training_panel.json", sorted(panel, key=lambda r: r["id"]))


def read_reviews(phase):
    frozen = PUBLIC / f"{phase}_frozen.json"
    hashes = read(frozen)
    panel = {r["id"] for r in read(PUBLIC / f"{phase}_panel.json")}
    reviewers = []
    for name in ("A", "B"):
        path = PUBLIC / f"{phase}_{name}.json"
        if digest(path) != hashes[path.name]:
            raise ValueError("Reviewer receipt changed")
        rows = read(path)
        if (
            len(rows) != len(panel)
            or {r["id"] for r in rows} != panel
            or any(
                not r["note"].strip()
                or any(type(r[k]) != bool for k in ("grammar", "meaning"))
                for r in rows
            )
        ):
            raise ValueError("Incomplete masked assessments")
        reviewers.append({r["id"]: r for r in rows})
    return reviewers


def freeze(phase):
    paths = [PUBLIC / f"{phase}_{arm}.json" for arm in ("A", "B")]
    record = PUBLIC / f"{phase}_frozen.json"
    with record.open("x") as f:
        json.dump({p.name: digest(p) for p in paths}, f, indent=2)
        f.write("\n")
    read_reviews(phase)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("prepare", "freeze-training", "freeze-held", "freeze-repertoire"),
    )
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    else:
        freeze(action.split("-")[1])
