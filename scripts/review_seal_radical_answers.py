"""Restore independent lexical-meaning ballots on the prefit radical panel."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import secrets
from zipfile import ZipFile

from scripts.assess_seal_radical_outputs import (
    ARMS,
    NATIVE,
    OUT,
    PANEL,
    PIN,
    PRIVATE,
    SPLITS,
    paired,
)
from scripts.assess_seal_gloss_meanings import ROLES, RUBRIC
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_codh_source as codh
from scripts.reserve_visual_derivative_assessment import read_rows, file_sha, sha
from scripts.review_tla_translation import zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_visual_derivative import zipped_rows

CONTEXT = ("source", "head", "opening", "xu_text", "variants", "fanqie")


def mask(numerical_pin):
    require(
        file_sha(OUT / "numerical.json") == numerical_pin and file_sha(PANEL) == PIN,
        "Wrong numerical release",
    )
    numeric = read(OUT / "numerical.json")
    require(file_sha(OUT / "exact.jsonl.gz") == numeric["exact"], "Changed exact rows")
    rows = read_rows(PRIVATE / "keys/rows.jsonl.gz")
    frozen = {r["id"]: r for r in read_rows(OUT / "exact.jsonl.gz")}
    images = {}
    with codh.crop_archive() as jpeg:
        for r, src in zip(rows, read(PANEL)["cases"], strict=True):
            require(
                all(
                    r[k] == src[k]
                    for k in ("id", "group", "source", "split", "ordinal")
                )
                and all(r[k] == v for k, v in frozen[r["id"]].items()),
                "Detached panel",
            )
            images[r["source"] + ".jpg"] = jpeg(r["id"])
    for split in SPLITS:
        with ZipFile(NATIVE / (split + ".pixels.zip")) as archive:
            for r in rows:
                if r["split"] != split:
                    continue
                for out in r["arms"].values():
                    if out["png"] is None:
                        continue
                    member = out["png"] + ".png"
                    image = archive.read(member)
                    require(sha(image) == out["png"], "Wrong native reply image")
                    images[member] = image
    archive = zip_bytes(images)
    seals = {}
    for role in ROLES:
        where = PRIVATE / role
        seed = PRIVATE / "keys" / (role + ".seed")
        if not seed.exists():
            save(seed, secrets.token_bytes(32))
            seed.chmod(0o600)
        opaque = seed.read_bytes()
        cards, seen = [], set()
        for r in rows:
            for text in sorted({v["answer"] for v in r["arms"].values()}):
                rendered = {v["png"] for v in r["arms"].values() if v["answer"] == text}
                require(
                    len(rendered) == 1,
                    "Identical wording has different original displays",
                )
                cid = h(opaque, r["id"], text)
                require(cid not in seen, "Card collision")
                seen.add(cid)
                cards.append(
                    dict(
                        id=cid,
                        answer=text,
                        answer_png=rendered.pop(),
                        **{k: r[k] for k in CONTEXT},
                    )
                )
        save(where / "crops.zip", archive)
        save(
            where / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda c: c["id"]),
                    rubric=RUBRIC
                    + " The archive also contains the original answer strips under their answer_png hash for every available rendering. Assess the recorded wording and mark any material uncertainty.",
                    crops_sha256=file_sha(where / "crops.zip"),
                    credit="NIJL, CODH/DHII and Kyoto University, TE00039 (CC BY-SA 4.0). Xu Shen’s dictionary, revised by Xu Xuan and colleagues, digital text from Shuowen.org (Apache-2.0).",
                )
            ),
        )
        seals[role] = dict(
            packet=file_sha(where / "packet.json"),
            crops=file_sha(where / "crops.zip"),
            cards=len(cards),
        )
    result = dict(
        numerical=numerical_pin,
        native=numeric["native"],
        reservation=PIN,
        rows=file_sha(PRIVATE / "keys/rows.jsonl.gz"),
        reviewers=seals,
    )
    save(OUT / "packet_seal.json", encode(result))
    print(file_sha(OUT / "packet_seal.json"), seals)


def join(seal_pin, primary, secondary):
    pins = dict(zip(ROLES, (primary, secondary), strict=True))
    require(
        primary != secondary
        and file_sha(OUT / "packet_seal.json") == seal_pin
        and all(
            file_sha(PRIVATE / role / "ballot.json") == pin
            for role, pin in pins.items()
        ),
        "Both original seals required",
    )
    seal = read(OUT / "packet_seal.json")
    require(
        file_sha(PRIVATE / "keys/rows.jsonl.gz") == seal["rows"]
        and file_sha(OUT / "numerical.json") == seal["numerical"],
        "Detached joins",
    )
    rows = read_rows(PRIVATE / "keys/rows.jsonl.gz")
    lookup = {r["source"]: r for r in rows}
    require(len(lookup) == len(rows) == 48, "Repeated panel source")
    records, reviewers, labels = [], {}, {}
    for role, pin in pins.items():
        where = PRIVATE / role
        packet = read(where / "packet.json")
        ballot = read(where / "ballot.json")
        snap = seal["reviewers"][role]
        require(
            file_sha(where / "packet.json") == snap["packet"] == ballot["packet_sha256"]
            and file_sha(where / "crops.zip") == snap["crops"] == packet["crops_sha256"]
            and ballot["familiarity"]
            and ballot["reviewer"],
            "Changed review materials",
        )
        by_reply = {}
        for c, v in zip(packet["cards"], ballot["votes"], strict=True):
            r = lookup[c["source"]]
            key = (r["id"], c["answer"])
            require(
                v["id"] == c["id"]
                and key not in by_reply
                and all(r[k] == c[k] for k in CONTEXT)
                and v["fidelity"] in ("whole", "partial", "none")
                and v["reason"].strip()
                and isinstance(v["uncertain"], bool),
                "Invalid vote",
            )
            require(
                (c["answer"], c["answer_png"])
                in {(o["answer"], o["png"]) for o in r["arms"].values()},
                "Wrong reply",
            )
            by_reply[key] = v
        labels[role] = {k: v["fidelity"] for k, v in by_reply.items()}
        totals = {}
        for split in SPLITS:
            subset = []
            for r in (r for r in rows if r["split"] == split):
                scored = {}
                for arm, out in r["arms"].items():
                    v = by_reply[r["id"], out["answer"]]
                    whole = (
                        bool(out["answer"].strip())
                        and v["fidelity"] == "whole"
                        and out["stop"] == "complete"
                    )
                    rec = {
                        k: r[k]
                        for k in (
                            "id",
                            "source",
                            "group",
                            "split",
                            "ordinal",
                            "head",
                            "opening",
                            "xu_id",
                            "gold_radical",
                            "radical_top1",
                            "target_seen_in_fit",
                        )
                    }
                    rec.update(
                        out,
                        arm=arm,
                        reviewer=role,
                        card=v["id"],
                        fidelity=v["fidelity"],
                        stopped_whole=whole,
                        reason=v["reason"],
                        uncertain=v["uncertain"],
                    )
                    records.append(rec)
                    scored[arm] = rec
                subset.append(dict(group=r["group"], id=r["id"], arms=scored))
            arms = {}
            for a in ARMS:
                v = [r["arms"][a] for r in subset]
                whole = [o for o in v if o["stopped_whole"]]
                arms[a] = dict(
                    n=len(v),
                    stopped_whole=len(whole),
                    visible=Counter(o["fidelity"] for o in v),
                    uncertain=sum(o["uncertain"] for o in v),
                    novel_outputs=sum(not o["wording_seen_in_fit"] for o in v),
                    novel_whole=sum(not o["wording_seen_in_fit"] for o in whole),
                )
            contrasts = {}
            examples = {}
            for a, b in combinations(ARMS, 2):
                contrasts[a + "__" + b] = paired(
                    subset, a, b, "stopped_whole", intervals=True
                )
                if a == "radical":
                    for name, x, y in (("gain", True, False), ("loss", False, True)):
                        case = next(
                            (
                                r
                                for r in subset
                                if r["arms"][a]["stopped_whole"] == x
                                and r["arms"][b]["stopped_whole"] == y
                            ),
                            None,
                        )
                        examples[name + "_vs_" + b] = (
                            None if case is None else [case["arms"][a], case["arms"][b]]
                        )
            totals[split] = dict(
                arms=arms,
                paired=contrasts,
                examples=examples,
                passes=all(
                    contrasts["radical__" + b]["interval"][0] > 0
                    for b in ("nearest", "direct")
                ),
            )
        reviewers[role] = dict(
            ballot=pin,
            familiarity=ballot["familiarity"],
            splits=totals,
            passes=all(v["passes"] for v in totals.values()),
        )
        save(OUT / (role + ".ballot.json"), (where / "ballot.json").read_bytes())
    require(
        labels["primary"].keys() == labels["secondary"].keys(),
        "Different visible cards",
    )
    agree = {}
    for split in (*SPLITS, "all"):
        ids = {r["id"] for r in rows if split == "all" or r["split"] == split}
        pairs = [
            (v, labels["secondary"][key])
            for key, v in labels["primary"].items()
            if key[0] in ids
        ]
        agree[split] = agreement(pairs)
        agree[split]["whole_agree"] = sum(
            (a == "whole") == (b == "whole") for a, b in pairs
        )
    save(OUT / "judgments.jsonl.gz", zipped_rows(records))
    names = (
        "judgments.jsonl.gz",
        "exact.jsonl.gz",
        "packet_seal.json",
        "numerical.json",
        "reservation.json",
        "primary.ballot.json",
        "secondary.ballot.json",
    )
    bound = {f: file_sha(OUT / f) for f in names}
    for split in SPLITS:
        examples = reviewers["primary"]["splits"][split]["examples"]
        with ZipFile(NATIVE / (split + ".pixels.zip")) as original:
            for pair in examples.values():
                for vote in pair or ():
                    members = [vote["source"] + ".jpg"]
                    if vote["png"] is not None:
                        members.append(vote["png"] + ".png")
                    for member in members:
                        key = "specimens/" + member
                        if key in bound:
                            continue
                        blob = original.read(member)
                        require(sha(blob) == member.split(".")[0], "Wrong example bytes")
                        save(OUT / key, blob)
                        bound[key] = sha(blob)
    result = dict(
        passes=reviewers["primary"]["passes"],
        native=seal["native"],
        agreement=agree,
        reviewers=reviewers,
        files=bound,
    )
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"), result["passes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("mask").add_argument("numerical")
    j = sub.add_parser("join")
    for k in ("seal", "primary", "secondary"):
        j.add_argument(k)
    args = p.parse_args()
    if args.mode == "mask":
        mask(args.numerical)
    else:
        join(args.seal, args.primary, args.secondary)
