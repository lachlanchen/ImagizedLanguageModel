"""Transfer sealed reader votes by original page bytes, reply bytes and termination."""

import argparse
from collections import Counter
from pathlib import Path

from scripts.assess_masked_count_definitions import NATIVE, OUT, PRIVATE, ROLES
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows
from scripts.score_derivative_heads import verified
from scripts.score_visual_derivative import verified_archive

OPEN = NATIVE.with_name("open_count_canvas")
RECEIPT = NATIVE.with_name("open_count_canvas_assessment") / "transfer.json"
ORIGINAL = "217c8a40f053681c26e9b6ed170772fec67d93840244e096915ce8014eb38362"
GRADES = "442719c37150211f1dcbdda1ce6418bd063fb4e1788d7986c7be44d5644b4ad6"
MODES = ("infill", "left")


def audit(pin):
    current = verified(OPEN / "freeze.json", pin)
    require(current["original"] == ORIGINAL, "Wrong original release")
    verified(NATIVE / "freeze.json", ORIGINAL)
    grades = verified(OUT / "result.json", GRADES)
    require(grades["native"] == ORIGINAL, "Wrong original grades")
    packets = read(OUT / "packet_seal.json")["reviewers"]
    first = verified_archive(NATIVE / "pixels.zip")
    second = verified_archive(OPEN / "pixels.zip")
    old = read_rows(NATIVE / "emissions.jsonl.gz")
    new = read_rows(OPEN / "emissions.jsonl.gz")
    eligible = {r["id"] for r in read_rows(OUT / "scores.jsonl.gz") if r["available"]}
    require(len(new) == len({r["id"] for r in new}) == 48, "Incomplete enrollment")
    occurrences = []
    for r, s in zip(old, new, strict=True):
        require(
            all(r[k] == s[k] for k in ("id", "split", "ordinal", "group", "source")),
            "Wrong source address",
        )
        src = s["source"]
        require(
            first[src] == second[src] and set(s["arms"]) == set(MODES),
            "Wrong page or modes",
        )
        for mode in MODES:
            orig, reply = r["arms"][mode], s["arms"][mode]
            require(first[orig["png"]] == second[reply["png"]], "Reply pixels differ")
            require(
                all(orig[k] == reply[k] for k in ("length", "planned_length", "stop")),
                "Length or termination differs",
            )
            require(
                [x["position"] for x in orig["trace"]]
                == [x["position"] for x in reply["trace"]],
                "Reveal order differs",
            )
            occurrences.append((s["split"], s["id"], mode, src, reply))
    original_votes = {
        (v["reviewer"], v["id"], v["arm"]): v
        for v in read_rows(OUT / "judgments.jsonl.gz")
    }
    results = {}
    for role in ROLES:
        path = PRIVATE / role
        packet_pin = packets[role]["packet"]
        ballot_pin = grades["reviewers"][role]["ballot"]
        require(
            file_sha(path / "packet.json") == packet_pin
            and file_sha(path / "ballot.json") == ballot_pin
            and file_sha(path / "images.zip") == packets[role]["images"],
            "Wrong review material",
        )
        ballot = read(path / "ballot.json")
        require(ballot["packet_sha256"] == packet_pin, "Ballot and packet differ")
        images = verified_archive(path / "images.zip")
        votes = {}
        for card, vote in zip(
            read(path / "packet.json")["cards"], ballot["votes"], strict=True
        ):
            k = (card["source_png"], card["answer_png"])
            require(k not in votes and card["id"] == vote["id"], "Wrong visible card")
            votes[k] = vote
        folds = {}
        for split in ("dev", "test"):
            folds[split] = {}
            for mode in MODES:
                counts = Counter()
                for fold, row_id, arm, src, reply in occurrences:
                    if (fold, arm) != (split, mode):
                        continue
                    counts["enrolled"] += 1
                    if row_id not in eligible:
                        counts["ungraded"] += 1
                        continue
                    png = reply["png"]
                    require(
                        images[src] == second[src] and images[png] == second[png],
                        "Frozen reviewer pixels differ from emitted pixels",
                    )
                    v = votes[src, png]
                    whole = (
                        v["fidelity"] == "whole" and reply["stop"] == "length_complete"
                    )
                    original = original_votes[role, row_id, mode]
                    require(
                        original["card"] == v["id"]
                        and original["fidelity"] == v["fidelity"]
                        and original["stopped_whole"] == whole,
                        "Original judgment differs",
                    )
                    counts[v["fidelity"]] += 1
                    counts["stopped_whole"] += whole
                    counts["transferred"] += 1
                folds[split][mode] = counts
        results[role] = dict(ballot=ballot_pin, packet=packet_pin, splits=folds)
    receipt = dict(
        open_freeze=pin,
        original_freeze=ORIGINAL,
        original_result=GRADES,
        audit_sha256=file_sha(Path(__file__)),
        families=len(new),
        equal_source_answer_stop_length_order=len(occurrences),
        reviewers=results,
        scope="Retrospective grade transfer on the same original pages and visible replies.",
    )
    save(RECEIPT, encode(receipt))
    print(file_sha(RECEIPT), RECEIPT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("open_freeze_sha256")
    audit(cli.parse_args().open_freeze_sha256)
