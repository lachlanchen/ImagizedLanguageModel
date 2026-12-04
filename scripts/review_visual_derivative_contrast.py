"""Assess existing definition PNGs on the separately reserved same-base pairs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import secrets
from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.compare_qwen_pictured_translation import render
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import (
    OUT as PRIMARY,
    SPLITS,
    file_sha,
    read_rows,
    sha,
)
from scripts.reserve_visual_derivative_contrast import OUT
from scripts.review_tla_translation import canon, zip_bytes
from scripts.review_visual_derivative import RUBRIC
from scripts.review_visual_usage import h
from scripts.score_visual_derivative import natural, zipped_rows

PRIVATE = Path("artifacts/masked_english_definition/packet_02")
ROSTER = OUT / "reservation.json"
ROSTER_SHA = "6e7e336ca6c5bb9c16a96ae372a9c477b076671e2c1ff128341d84af9e78256f"
ARMS = ("masked", "edit", "swapped_masked", "swapped_edit")
COMPARISONS = (
    ("masked", "swapped_masked"),
    ("masked", "edit"),
    ("edit", "swapped_edit"),
)


def joined_inputs(native_pin, qwen_pin, primary_ballot, secondary_ballot):
    require(
        primary_ballot != secondary_ballot and file_sha(ROSTER) == ROSTER_SHA,
        "Wrong primary ballot seals or contrast reservation",
    )
    for role, expected in (
        ("primary", primary_ballot),
        ("secondary", secondary_ballot),
    ):
        require(
            file_sha(PRIMARY / "reading" / role / "ballot.json") == expected,
            "Primary review still incomplete",
        )
    primary = read(PRIMARY / "result.json")
    require(
        primary["reviewers"]["primary"]["ballot"] == primary_ballot
        and primary["reviewers"]["secondary"]["ballot"] == secondary_ballot,
        "Parent assessment did not bind both original ballots",
    )
    require(
        file_sha(PRIMARY / "numeric.json") == primary["numeric"],
        "Numerical join changed",
    )
    scores = read(PRIMARY / "numeric.json")
    require(
        (scores["native"], scores["qwen"]) == (native_pin, qwen_pin)
        and file_sha(PRIMARY / "scores.jsonl.gz") == scores["ledger_sha256"],
        "Different release or scores",
    )
    data.authenticate(native_pin, qwen_pin)
    lookup = {r["id"]: r for r in read_rows(PRIMARY / "scores.jsonl.gz")}
    rows, originals = [], {}
    roster = read(ROSTER)
    for split in SPLITS:
        with ZipFile(data.NATIVE / (split + ".pixels.zip")) as images:
            for pair in roster["cases"][split]:
                members = pair["members"]
                for member, partner in zip(members, reversed(members), strict=True):
                    own, other = lookup[member["id"]], lookup[partner["id"]]
                    require(
                        own["source"] == member["source"]
                        and own["group"] == pair["group"]
                        and own["fields"]
                        == dict(
                            head=member["head"],
                            base=pair["base"],
                            affix=member["affix"],
                            base_gloss=pair["base_gloss"],
                        ),
                        "Wrong recipient",
                    )
                    page = images.read(own["source"] + ".png")
                    require(
                        sha(page) == own["source"]
                        and ink.read_source(page) == own["fields"],
                        "Different original page",
                    )
                    originals[own["source"]] = page
                    arms = {}
                    for method in ARMS:
                        donor = other if method.startswith("swapped_") else own
                        answer = donor["arms"][method.removeprefix("swapped_")]
                        raw = images.read(answer["png"] + ".png")
                        require(
                            sha(raw) == answer["png"]
                            and ink.read_answer(raw) == answer["text"],
                            "Different original output",
                        )
                        arms[method] = dict(
                            answer_source_id=donor["id"],
                            **{k: answer[k] for k in ("text", "png", "stop")},
                        )
                    rows.append(
                        dict(
                            id=own["id"],
                            partner_id=other["id"],
                            group=pair["group"],
                            split=split,
                            source=own["source"],
                            fields=own["fields"],
                            references=own["references"],
                            addresses=own["addresses"],
                            arms=arms,
                        )
                    )
    return rows, originals


def cards(rows, originals, seed):
    visible, key, images = [], {}, {}
    for row in rows:
        groups = defaultdict(list)
        for method in ARMS:
            groups[canon(row["arms"][method]["text"])].append(method)
        images[row["source"] + ".png"] = originals[row["source"]]
        for text, methods in groups.items():
            cid = h(seed, row["id"], text)
            require(cid not in key, "Duplicate opaque ID")
            pic = render(text)
            digest = sha(pic)
            images[digest + ".png"] = pic
            visible.append(
                dict(
                    id=cid,
                    source_png=row["source"],
                    **row["fields"],
                    references=row["references"],
                    answer=text,
                    answer_png=digest,
                )
            )
            key[cid] = dict(id=row["id"], arms=methods)
    return sorted(visible, key=lambda c: c["id"]), key, images


def packet(native, qwen, primary, secondary):
    rows, originals = joined_inputs(native, qwen, primary, secondary)
    seed = PRIVATE / "keys/seed"
    if not seed.exists():
        save(seed, secrets.token_bytes(32))
        seed.chmod(0o600)
    shown, key, images = cards(rows, originals, seed.read_bytes())
    folder = PRIVATE / "reader"
    save(folder / "images.zip", zip_bytes(images))
    save(
        folder / "packet.json",
        encode(
            dict(
                cards=shown,
                images_sha256=file_sha(folder / "images.zip"),
                rubric=RUBRIC,
                credit="Princeton WordNet 3.0; English Wiktionary contributors via Kaikki (CC BY-SA 4.0).",
            )
        ),
    )
    save(PRIVATE / "keys/key.json", encode(key))
    save(OUT / "recipients.jsonl.gz", zipped_rows(rows))
    receipt = dict(
        reservation=ROSTER_SHA,
        native=native,
        qwen=qwen,
        primary_ballot=primary,
        secondary_ballot=secondary,
        recipients=file_sha(OUT / "recipients.jsonl.gz"),
        cards=len(shown),
        packet=file_sha(folder / "packet.json"),
        images=file_sha(folder / "images.zip"),
        key=file_sha(PRIVATE / "keys/key.json"),
    )
    save(OUT / "packet_seal.json", encode(receipt))
    print(receipt["packet"], len(shown))


def paired_bits(bits):
    tally = Counter(bits)
    return dict(
        both=tally[True, True],
        gains=tally[True, False],
        losses=tally[False, True],
        neither=tally[False, False],
    )


def summarize(rows, grades):
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    comparisons = {}
    per_pair = []
    for group, pair in by_group.items():
        a, b = pair
        require(
            a["partner_id"] == b["id"] and b["partner_id"] == a["id"],
            "Contrast pairing changed",
        )

        def synsets(r):
            return {(s["pos"], s["offset"]) for sense in r["addresses"] for s in sense}

        per_pair.append(
            dict(
                split=a["split"],
                group=group,
                members=[a["id"], b["id"]],
                shared_reference_texts=sorted(
                    set(a["references"]) & set(b["references"])
                ),
                shared_synsets=sorted(synsets(a) & synsets(b)),
                identical_png={
                    m: a["arms"][m]["png"] == b["arms"][m]["png"]
                    for m in ("masked", "edit")
                },
                identical_visible={
                    m: canon(a["arms"][m]["text"]) == canon(b["arms"][m]["text"])
                    for m in ("masked", "edit")
                },
                both_stopped_whole={
                    m: all(grades[r["id"], m]["stopped_whole"] for r in pair)
                    for m in ARMS
                },
            )
        )
    for m, c in COMPARISONS:
        comparisons[m + "_vs_" + c] = dict(
            recipients=paired_bits(
                (
                    grades[r["id"], m]["stopped_whole"],
                    grades[r["id"], c]["stopped_whole"],
                )
                for r in rows
            ),
            complete_pairs=paired_bits(
                (p["both_stopped_whole"][m], p["both_stopped_whole"][c])
                for p in per_pair
            ),
        )
    totals = {}
    for m in ARMS:
        votes = [grades[r["id"], m] for r in rows]
        totals[m] = dict(
            stopped_whole=sum(v["stopped_whole"] for v in votes),
            both_members=sum(p["both_stopped_whole"][m] for p in per_pair),
            visible=Counter(v["fidelity"] for v in votes),
            uncertain=sum(v["uncertain"] for v in votes),
            unsupported=sum(v["unsupported"] for v in votes),
            stops=Counter(v["stop"] for v in votes),
        )
    summary = dict(
        pairs=len(per_pair),
        recipients=len(rows),
        arms=totals,
        comparisons=comparisons,
        pairs_sharing_definition=sum(
            bool(p["shared_reference_texts"]) for p in per_pair
        ),
        pairs_sharing_synset=sum(bool(p["shared_synsets"]) for p in per_pair),
        identical_png={
            m: sum(p["identical_png"][m] for p in per_pair) for m in ("masked", "edit")
        },
        identical_visible={
            m: sum(p["identical_visible"][m] for p in per_pair)
            for m in ("masked", "edit")
        },
    )
    return summary, per_pair


def join(ballot_pin):
    receipt = read(OUT / "packet_seal.json")
    folder = PRIVATE / "reader"
    for path, expected in (
        (folder / "ballot.json", ballot_pin),
        (folder / "packet.json", receipt["packet"]),
        (folder / "images.zip", receipt["images"]),
        (PRIVATE / "keys/key.json", receipt["key"]),
        (OUT / "recipients.jsonl.gz", receipt["recipients"]),
    ):
        require(file_sha(path) == expected, "Changed supplemental artifacts")
    rows = read_rows(OUT / "recipients.jsonl.gz")
    key = read(PRIVATE / "keys/key.json")
    visible = read(folder / "packet.json")
    ballot = read(folder / "ballot.json")
    require(
        ballot["packet_sha256"] == receipt["packet"]
        and ballot["familiarity"]
        and ballot["reviewer"],
        "Unbound supplemental ballot",
    )
    # Reconstruct the mapping independently from original surfaces and the visible recipient.
    lookup = {
        (r["source"], canon(v["text"])): r for r in rows for v in r["arms"].values()
    }
    grades = {}
    for card, vote in zip(visible["cards"], ballot["votes"], strict=True):
        cid = vote["id"]
        r = lookup.pop((card["source_png"], card["answer"]))
        methods = [m for m in ARMS if canon(r["arms"][m]["text"]) == card["answer"]]
        require(
            card["id"] == cid
            and key.pop(cid) == dict(id=r["id"], arms=methods)
            and card["references"] == r["references"]
            and all(card[k] == t for k, t in r["fields"].items()),
            "Card source, answer, reference or mapping differs",
        )
        require(
            vote["fidelity"] in ("whole", "partial", "none", "ungradable")
            and vote["reason"].strip()
            and all(
                isinstance(vote[k], bool)
                for k in ("uncertain", "unsupported", "standalone", "specific")
            ),
            "Invalid grade",
        )
        if vote["fidelity"] == "whole":
            require(
                vote["standalone"]
                and vote["specific"]
                and not vote["unsupported"]
                and bool(card["answer"]),
                "Inconsistent whole judgment",
            )
        for m in methods:
            v = r["arms"][m]
            grades[r["id"], m] = dict(
                split=r["split"],
                group=r["group"],
                id=r["id"],
                partner_id=r["partner_id"],
                source=r["source"],
                answer_source_id=v["answer_source_id"],
                arm=m,
                png=v["png"],
                stop=v["stop"],
                stopped_whole=vote["fidelity"] == "whole"
                and natural(v["stop"])
                and bool(card["answer"]),
                card=cid,
                **{
                    k: vote[k]
                    for k in (
                        "fidelity",
                        "standalone",
                        "specific",
                        "unsupported",
                        "uncertain",
                        "reason",
                    )
                },
            )
    require(
        not key and not lookup and len(grades) == len(rows) * 4,
        "Missing or repeated vote",
    )
    pairs = []
    stats = {}
    for split in SPLITS:
        stats[split], records = summarize(
            [r for r in rows if r["split"] == split], grades
        )
        pairs.extend(records)
    save(
        OUT / "judgments.jsonl.gz",
        zipped_rows(grades[r["id"], m] for r in rows for m in ARMS),
    )
    save(OUT / "pairs.jsonl.gz", zipped_rows(pairs))
    for name in ("packet.json", "ballot.json", "images.zip"):
        save(OUT / "reading" / name, (folder / name).read_bytes())
    save(OUT / "reading/key.json", (PRIVATE / "keys/key.json").read_bytes())
    save(
        OUT / "result.json",
        encode(
            dict(
                splits=stats,
                ballot=ballot_pin,
                packet_seal=file_sha(OUT / "packet_seal.json"),
                familiarity=ballot["familiarity"],
                judgments=file_sha(OUT / "judgments.jsonl.gz"),
                pairs=file_sha(OUT / "pairs.jsonl.gz"),
            )
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("mask")
    for arg in ("native", "qwen", "primary", "secondary"):
        p.add_argument(arg)
    sub.add_parser("join").add_argument("ballot")
    args = parser.parse_args()
    if args.step == "mask":
        packet(args.native, args.qwen, args.primary, args.secondary)
    else:
        join(args.ballot)
