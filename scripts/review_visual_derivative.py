"""Mask the original pictured derivative panels, then restore both sealed ballots."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import secrets

import numpy as np

from scripts.assess_visual_usage import encode, read, require, save
from scripts.compare_qwen_pictured_translation import render
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    OUT,
    SPLITS,
    file_sha,
    read_rows,
    sha,
)
from scripts.review_tla_translation import canon, zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_visual_derivative import METHODS, evaluate, natural, zipped_rows

ROLES = ("primary", "secondary")
PRIVATE = Path("artifacts/masked_english_definition/packet_01")
RUBRIC = (
    "Judge each English reply to the pictured request independently. The four rows of the "
    "source image are the derived headword, base, affix and a definition of the base. All "
    "reference senses are supplied. Credit whole when the reply is an intelligible, standalone "
    "dictionary definition of the derivative, expressing a complete defensible attested sense "
    "including essential relation, category, participant, restrictions and polarity. Dictionary "
    "fragments can be complete. Partial requires substantive supported meaning. A plausible "
    "keyword, circular restatement or unsupported material claim cannot earn whole. Record "
    "none for wrong, empty or unrelated replies; use ungradable when genuinely indeterminate. "
    "Do not infer a likely ending or correct a malformed reply. Give each opaque card one vote "
    "in packet order with id, fidelity (whole/partial/none/ungradable), standalone (bool), "
    "specific (bool), unsupported (bool), uncertain (bool), and reason (case-specific English "
    "explanation). For whole, standalone and specific must be true, unsupported false. Return "
    "ballot.json with reviewer, familiarity including prior roles, packet_sha256, votes. "
    "Use only this packet and its images. Keep assignments and judgments confidential through both seals."
)


def group_replies(row):
    groups = defaultdict(list)
    for arm in METHODS:
        groups[canon(row["arms"][arm]["text"])].append(arm)
    return groups


def make_cards(rows, originals, seed):
    cards, key, images = [], {}, {}

    def put(png):
        name = sha(png)
        images[name + ".png"] = png
        return name

    for row in rows:
        page = put(originals[row["source"]])
        for text, arms in group_replies(row).items():
            cid = h(seed, row["id"], text)
            require(cid not in key, "Opaque card collision")
            cards.append(
                dict(
                    id=cid,
                    source_png=page,
                    **row["fields"],
                    references=row["references"],
                    answer=text,
                    answer_png=put(render(text)),
                )
            )
            key[cid] = dict(id=row["id"], arms=arms)
    return sorted(cards, key=lambda c: c["id"]), key, images


def mask(native, qwen):
    rows, originals = evaluate(native, qwen)
    require(
        all(sum(r["split"] == s for r in rows) == 24 for s in SPLITS),
        "Incomplete panel",
    )
    seals, seen = {}, set()
    for role in ROLES:
        folder = PRIVATE / role
        seedfile = PRIVATE / "keys" / (role + ".seed")
        if not seedfile.exists():
            save(seedfile, secrets.token_bytes(32))
            seedfile.chmod(0o600)
        cards, key, images = make_cards(rows, originals, seedfile.read_bytes())
        require(seen.isdisjoint(key), "Reviewer masks overlap")
        seen.update(key)
        save(folder / "images.zip", zip_bytes(images))
        save(
            folder / "packet.json",
            encode(
                dict(
                    cards=cards,
                    images_sha256=file_sha(folder / "images.zip"),
                    rubric=RUBRIC,
                    credit="English definitions from Princeton WordNet 3.0. Morphological relations from English Wiktionary contributors via Kaikki (CC BY-SA 4.0).",
                )
            ),
        )
        keyfile = PRIVATE / "keys" / (role + ".json")
        save(keyfile, encode(key))
        seals[role] = dict(
            cards=len(cards),
            packet=file_sha(folder / "packet.json"),
            images=file_sha(folder / "images.zip"),
            key=file_sha(keyfile),
        )
    save(
        OUT / "packet_seal.json",
        encode(dict(reviewers=seals, numeric=file_sha(OUT / "numeric.json"))),
    )
    print(json.dumps(seals))


def resolve(role, ballot_pin, seal, rows):
    folder = PRIVATE / role
    keyfile = PRIVATE / "keys" / (role + ".json")
    require(
        file_sha(folder / "ballot.json") == ballot_pin
        and file_sha(keyfile) == seal["key"]
        and file_sha(folder / "packet.json") == seal["packet"]
        and file_sha(folder / "images.zip") == seal["images"],
        "Reviewer binding changed",
    )
    ballot, packet, key = (
        read(folder / "ballot.json"),
        read(folder / "packet.json"),
        read(keyfile),
    )
    require(
        ballot["reviewer"]
        and ballot["familiarity"]
        and ballot["packet_sha256"] == seal["packet"],
        "Unbound reader",
    )
    seed = (PRIVATE / "keys" / (role + ".seed")).read_bytes()
    lookup = {
        h(seed, r["id"], t): (r, t, arms)
        for r in rows
        for t, arms in group_replies(r).items()
    }
    votes = {}
    for card, vote in zip(packet["cards"], ballot["votes"], strict=True):
        cid = vote["id"]
        row, text, assigned = lookup.pop(cid)
        fidelity = vote["fidelity"]
        require(
            card["id"] == cid
            and key[cid] == {"id": row["id"], "arms": assigned}
            and card["answer"] == text
            and card["references"] == row["references"]
            and card["source_png"] == row["source"]
            and all(card[k] == row["fields"][k] for k in FIELDS),
            "Wrong card join",
        )
        flags = ("standalone", "specific", "unsupported", "uncertain")
        require(
            all(isinstance(vote[f], bool) for f in flags)
            and vote["reason"].strip()
            and fidelity in ("whole", "partial", "none", "ungradable"),
            "Invalid vote",
        )
        if fidelity == "whole":
            require(
                vote["standalone"]
                and vote["specific"]
                and not vote["unsupported"]
                and bool(text),
                "Whole vote inconsistent with rubric",
            )
        for arm in assigned:
            val = row["arms"][arm]
            votes[row["id"], arm] = dict(
                id=row["id"],
                group=row["group"],
                split=row["split"],
                reviewer=role,
                arm=arm,
                card=cid,
                png=val["png"],
                stop=val["stop"],
                fidelity=fidelity,
                **{f: vote[f] for f in flags},
                reason=vote["reason"],
                stopped_whole=fidelity == "whole"
                and natural(val["stop"])
                and bool(text),
            )
    require(not lookup and len(votes) == 48 * len(METHODS), "Incomplete vote join")
    return votes, ballot["familiarity"]


def paired(rows, votes, comparator):
    ordered = sorted(rows, key=lambda r: r["group"].encode())
    require(len({r["group"] for r in ordered}) == len(ordered), "Cluster repeated")
    joint = [
        (
            votes[r["id"], "masked"]["stopped_whole"],
            votes[r["id"], comparator]["stopped_whole"],
        )
        for r in ordered
    ]
    delta = np.array([int(x) - int(y) for x, y in joint])
    rng = np.random.Generator(np.random.PCG64(20261205))
    sampled = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(1)
    return dict(
        both=joint.count((True, True)),
        gain=joint.count((True, False)),
        loss=joint.count((False, True)),
        neither=joint.count((False, False)),
        difference=float(delta.mean()),
        interval=np.percentile(sampled, [2.5, 97.5]).tolist(),
    )


def summarize(rows, votes):
    counts = {}
    for arm in METHODS:
        by_arm = [votes[r["id"], arm] for r in rows]
        counts[arm] = dict(
            n=len(rows),
            stopped_whole=sum(v["stopped_whole"] for v in by_arm),
            visible=Counter(v["fidelity"] for v in by_arm),
            uncertain=sum(v["uncertain"] for v in by_arm),
            unsupported=sum(v["unsupported"] for v in by_arm),
            by_wording={},
        )
        for name, pred in (
            ("seen_fit", lambda v: v["matches_fit"]),
            ("new_composition", lambda v: v["new_composition"]),
            ("unseen_word_copied", lambda v: bool(v["unseen_words_in_source"])),
            ("unseen_word_absent_source", lambda v: bool(v["unseen_words_elsewhere"])),
        ):
            members = [r for r in rows if pred(r["arms"][arm])]
            counts[arm]["by_wording"][name] = dict(
                n=len(members),
                stopped_whole=sum(
                    votes[r["id"], arm]["stopped_whole"] for r in members
                ),
            )
    pairs = {a: paired(rows, votes, a) for a in METHODS if a != "masked"}
    first = {}
    for comp in ("edit", "nearest", "exchanged"):
        for label, target in (("gain", (True, False)), ("loss", (False, True))):
            first[label + "_vs_" + comp] = next(
                (
                    r["id"]
                    for r in rows
                    if tuple(
                        votes[r["id"], a]["stopped_whole"] for a in ("masked", comp)
                    )
                    == target
                ),
                None,
            )
    for label, pred in (
        ("new_composition", lambda v: v["new_composition"]),
        (
            "unseen_word",
            lambda v: v["unseen_words_in_source"] or v["unseen_words_elsewhere"],
        ),
    ):
        first[label + "_whole"] = next(
            (
                r["id"]
                for r in rows
                if votes[r["id"], "masked"]["stopped_whole"]
                and pred(r["arms"]["masked"])
            ),
            None,
        )
    return dict(
        arms=counts,
        paired=pairs,
        first=first,
        passes=all(
            pairs[a]["interval"][0] > 0 for a in ("edit", "nearest", "exchanged")
        ),
    )


def join(primary, secondary):
    require(primary != secondary, "Repeated ballot")
    seals = read(OUT / "packet_seal.json")
    require(
        seals["numeric"] == file_sha(OUT / "numeric.json"), "Numerical scores changed"
    )
    stats = read(OUT / "numeric.json")
    require(
        stats["ledger_sha256"] == file_sha(OUT / "scores.jsonl.gz"),
        "Score ledger changed",
    )
    rows = [r for r in read_rows(OUT / "scores.jsonl.gz") if "qwen" in r["arms"]]
    votes, result = {}, dict(reviewers={}, agreement={}, numeric=seals["numeric"])
    for role, pin in zip(ROLES, (primary, secondary)):
        votes[role], familiarity = resolve(role, pin, seals["reviewers"][role], rows)
        splits = {
            s: summarize([r for r in rows if r["split"] == s], votes[role])
            for s in SPLITS
        }
        result["reviewers"][role] = dict(
            splits=splits,
            familiarity=familiarity,
            ballot=pin,
            passes=all(v["passes"] for v in splits.values()),
        )
        folder = OUT / "reading" / role
        for name in ("ballot.json", "packet.json", "images.zip"):
            save(folder / name, (PRIVATE / role / name).read_bytes())
        save(
            folder / "mapping.json", (PRIVATE / "keys" / (role + ".json")).read_bytes()
        )
    for s in SPLITS:
        pairs = []
        for r in rows:
            if r["split"] == s:
                for arms in group_replies(r).values():
                    pairs.append(
                        tuple(
                            votes[role][r["id"], arms[0]]["fidelity"] for role in ROLES
                        )
                    )
        result["agreement"][s] = agreement(pairs)
    judgments = [
        votes[role][r["id"], arm] for role in ROLES for r in rows for arm in METHODS
    ]
    save(OUT / "judgments.jsonl.gz", zipped_rows(judgments))
    result["passes"] = result["reviewers"]["primary"]["passes"]
    result["files"] = {
        str(p.relative_to(OUT)): file_sha(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file()
        and p.name not in {"result.json", "recount.json"}
        and "specimens" not in p.parts
    }
    save(OUT / "result.json", encode(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    m = sub.add_parser("mask")
    m.add_argument("native")
    m.add_argument("qwen")
    j = sub.add_parser("join")
    j.add_argument("primary")
    j.add_argument("secondary")
    args = p.parse_args()
    if args.step == "mask":
        mask(args.native, args.qwen)
    else:
        join(args.primary, args.secondary)
