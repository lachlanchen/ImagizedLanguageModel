"""Verify a text-only relay against original depicted requests and regrade both replies."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
import secrets
from zipfile import ZipFile

import numpy as np

from scripts import assess_visual_usage as audit
from scripts.compare_qwen_pictured_translation import render
from scripts.reserve_tla_glossary_assessment import (
    PUB as FIRST,
    QWEN,
    ROOT,
    SPLITS,
    checked,
    require,
)
from scripts.review_tla_translation import CREDIT, RUBRIC, canon, zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_tla_glossary_assessment import PRIVATE as ORIGINAL_REVIEW
from scripts.score_tla_translation import gzip_jsonl, pin, png_bank

RELAY = ROOT / "references/evidence/tla_glossary_relay"
PUB = ROOT / "references/evidence/tla_cue_only_assessment"
PRIVATE = ROOT / "artifacts/masked_egyptian_reading/packet_03"
PROTOCOL = ROOT / "references/tla_cue_only_assessment_protocol.md"
PROTOCOL_SHA = "d60fd90af0979261165080411dae619f0a85a16242e716aeb45b418e5496c93a"
FULL_SHA = "074ff5e6074349e98a032febe4a06bf38506a90da52adccc3ab97d20849fe2d0"
MODES = ("relay", "full")


def without_image(original):
    request = deepcopy(original)
    attachments = request["messages"][1].pop("images")
    require(len(attachments) == 1, "Original request needs exactly one image")
    return request


def mask(relay_sha, primary_sha):
    checked(PROTOCOL, PROTOCOL_SHA)
    first = audit.read(FIRST / "packets.json")
    require(first["qwen_sha256"] == FULL_SHA, "Unexpected primary model")
    old_ballot = json.loads(
        checked(ORIGINAL_REVIEW / "primary/ballot.json", primary_sha)
    )
    require(
        old_ballot["packet_sha256"] == first["packets"]["primary"]["packet"]
        and len(old_ballot["votes"]) == first["packets"]["primary"]["cards"],
        "Unbound primary seal",
    )
    rows = list(
        map(
            json.loads,
            gzip.decompress(
                checked(FIRST / "records.jsonl.gz", first["records"])
            ).splitlines(),
        )
    )
    seal = pin(RELAY, relay_sha)
    pin(QWEN, FULL_SHA)
    require(
        seal["bindings"][str(PROTOCOL.relative_to(ROOT))] == PROTOCOL_SHA
        and seal["bindings"][str((QWEN / "freeze.json").relative_to(ROOT))] == FULL_SHA,
        "Unbound supplementary intervention",
    )
    seeds = PRIVATE / "key/seed"
    if not seeds.exists():
        audit.save(seeds, secrets.token_bytes(32))
        seeds.chmod(0o600)
    seed = seeds.read_bytes()
    cards = []
    key = {}
    images = {}
    joined = []
    originals = {}

    def put(blob):
        digest = sha256(blob).hexdigest()
        images[digest + ".png"] = blob
        return digest

    with ZipFile(QWEN / "raw.zip") as fullraw, ZipFile(RELAY / "raw.zip") as raw:
        for sp, prefix in SPLITS.items():
            rpng = png_bank(RELAY / (prefix + "pixels.zip"))
            fpng = png_bank(QWEN / (prefix + "pixels.zip"))
            outputs = audit.read(RELAY / (prefix + "emissions.json"))["cases"]
            for r, out in zip(
                [row for row in rows if row["split"] == sp], outputs, strict=True
            ):
                require(
                    (out["id"], out["component"], out["source_png"])
                    == (r["id"], r["component"], r["source"])
                    and set(out["arms"]) == {"relay"},
                    "Wrong relay source or condition",
                )
                source = fpng[r["source"]]
                require(source == rpng[r["source"]], "Mismatched original page")
                o = out["arms"]["relay"]
                f = r["arms"]["context"]
                original_request = json.loads(fullraw.read(f["request_member"]))
                for name in ("request", "utf8", "http"):
                    blob = raw.read(o[name + "_member"])
                    require(
                        sha256(blob).hexdigest() == o[name + "_sha256"],
                        "Corrupt relay " + name,
                    )
                request = json.loads(raw.read(o["request_member"]))
                require(
                    request == without_image(original_request),
                    "Relay changed more than the image attachment",
                )
                text = raw.read(o["utf8_member"]).decode()
                require(
                    text == o["text"] and render(text) == rpng[o["png"]],
                    "Relay text and pixels differ",
                )
                if o["stop"] in ("eos", "cap"):
                    http = json.loads(raw.read(o["http_member"]))
                    require(
                        http["done"]
                        and http["message"]["content"] == text
                        and http["done_reason"]
                        == {"eos": "stop", "cap": "length"}[o["stop"]],
                        "Relay terminal response mismatch",
                    )
                else:
                    require(o["stop"] == "failed", "Unknown relay termination")
                modes = dict(
                    relay={
                        k: o[k]
                        for k in (
                            "png",
                            "text",
                            "stop",
                            "request_member",
                            "http_member",
                        )
                    },
                    full=f,
                )
                joins = {
                    k: r[k]
                    for k in (
                        "id",
                        "split",
                        "source",
                        "corpus",
                        "row",
                        "component",
                        "references",
                    )
                }
                joined.append(dict(**joins, arms=modes))
                refs = [
                    dict(text=t, png=put(render(t)))
                    for t in dict.fromkeys(canon(e["text"]) for e in r["references"])
                ]
                originals[r["source"]] = source
                originals[f["png"]] = fpng[f["png"]]
                originals[o["png"]] = rpng[o["png"]]
                for t in dict.fromkeys(canon(v["text"]) for v in modes.values()):
                    ident = h(seed, r["id"], t)
                    key[ident] = dict(
                        id=r["id"],
                        arms=[k for k, v in modes.items() if canon(v["text"]) == t],
                    )
                    cards.append(
                        dict(
                            id=ident,
                            source_png=put(source),
                            answer=t,
                            answer_png=put(render(t)),
                            references=refs,
                        )
                    )
    require(
        len(joined) == 32
        and len(cards) == len(key)
        and sum(len(v["arms"]) for v in key.values()) == 64,
        "Incomplete supplemental review",
    )
    folder = PRIVATE / "reader"
    audit.save(folder / "images.zip", zip_bytes(images))
    cards.sort(key=lambda x: x["id"])
    packet = dict(
        cards=cards,
        images_sha256=audit.hashfile(folder / "images.zip"),
        credit=CREDIT,
        rubric=RUBRIC,
    )
    audit.save(folder / "packet.json", audit.encode(packet))
    audit.save(PRIVATE / "key/mapping.json", audit.encode(key))
    audit.save(PUB / "records.jsonl.gz", gzip_jsonl(joined))
    audit.save(
        PRIVATE / "key/originals.zip",
        zip_bytes({k + ".png": v for k, v in originals.items()}),
    )
    report = dict(
        full_sha256=FULL_SHA,
        relay_sha256=relay_sha,
        primary_ballot=primary_sha,
        packet=audit.hashfile(folder / "packet.json"),
        images=packet["images_sha256"],
        cards=len(cards),
        records=audit.hashfile(PUB / "records.jsonl.gz"),
        mapping=audit.hashfile(PRIVATE / "key/mapping.json"),
        originals=audit.hashfile(PRIVATE / "key/originals.zip"),
    )
    audit.save(PUB / "packet_seal.json", audit.encode(report))
    print(json.dumps(report))


def reduce_cases(rows, votes):
    hits = {
        k: {r["id"] for r in rows if votes[r["id"], k]["stopped_whole"]} for k in MODES
    }
    diffs = [
        int(r["id"] in hits["relay"]) - int(r["id"] in hits["full"])
        for r in sorted(rows, key=lambda r: r["component"].encode())
    ]
    rng = np.random.Generator(np.random.PCG64(20261209))
    interval = np.quantile(
        rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1),
        [0.025, 0.975],
    ).tolist()
    relay, full = (hits[k] for k in MODES)
    pairs = dict(
        common=len(relay & full),
        gains=len(relay - full),
        losses=len(full - relay),
        neither=len(rows) - len(relay | full),
    )
    first = {}
    for k, idx in (("first_gain", relay - full), ("first_loss", full - relay)):
        first[k] = next(
            (
                r["id"]
                for r in sorted(rows, key=lambda r: (r["corpus"], r["row"], r["id"]))
                if r["id"] in idx
            ),
            None,
        )
    counts = {}
    for k in MODES:
        v = [votes[r["id"], k] for r in rows]
        counts[k] = dict(
            whole=len(hits[k]),
            visible=Counter(x["fidelity"] for x in v),
            partial_or_whole=sum(x["fidelity"] in ("whole", "partial") for x in v),
            stops=Counter(x["stop"] for x in v),
            uncertain=sum(x["uncertain"] for x in v),
        )
    return dict(
        n=len(rows),
        arms=counts,
        pairs=pairs,
        delta=float(np.mean(diffs)),
        interval=interval,
        first=first,
    )


def join(ballot_sha):
    meta = audit.read(PUB / "packet_seal.json")
    rows = list(
        map(
            json.loads,
            gzip.decompress(
                checked(PUB / "records.jsonl.gz", meta["records"])
            ).splitlines(),
        )
    )
    by_id = {r["id"]: r for r in rows}
    folder = PRIVATE / "reader"
    ballot_blob = checked(folder / "ballot.json", ballot_sha)
    ballot = json.loads(ballot_blob)
    key = json.loads(checked(PRIVATE / "key/mapping.json", meta["mapping"]))
    packet = json.loads(checked(folder / "packet.json", meta["packet"]))
    require(
        ballot["packet_sha256"] == meta["packet"]
        and ballot["familiarity"]
        and ballot["reviewer"]
        and audit.hashfile(folder / "images.zip") == meta["images"],
        "Wrong supplemental ballot",
    )
    votes = {}
    visible = {
        (r["source"], canon(v["text"])): r["id"]
        for r in rows
        for v in r["arms"].values()
    }
    for c, v in zip(packet["cards"], ballot["votes"], strict=True):
        k = c["id"]
        require(
            k == v["id"]
            and v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and isinstance(v["intelligible"], bool)
            and isinstance(v["uncertain"], bool)
            and v["reason"].strip(),
            "Invalid vote",
        )
        row = by_id[visible.pop((c["source_png"], c["answer"]))]
        require(
            row["id"] == key[k]["id"]
            and [e["text"] for e in c["references"]]
            == list(dict.fromkeys(canon(e["text"]) for e in row["references"])),
            "Supplemental source mismatch",
        )
        methods = {
            name for name, a in row["arms"].items() if canon(a["text"]) == c["answer"]
        }
        require(methods == set(key[k]["arms"]), "Visible reply recount mismatch")
        for mode in sorted(methods):
            out = row["arms"][mode]
            votes[row["id"], mode] = dict(
                id=row["id"],
                split=row["split"],
                component=row["component"],
                arm=mode,
                card=k,
                png=out["png"],
                stop=out["stop"],
                **{
                    k: v[k] for k in ("fidelity", "intelligible", "uncertain", "reason")
                },
                stopped_whole=bool(
                    c["answer"]
                    and v["intelligible"]
                    and v["fidelity"] == "whole"
                    and out["stop"] == "eos"
                ),
            )
    require(not visible and len(votes) == 64, "Incomplete visible reply recount")
    main = audit.read(FIRST / "result.json")
    require(
        main["ballots"]["primary"] == meta["primary_ballot"],
        "Primary repeat-reading seal changed",
    )
    original = {
        v["id"]: v
        for v in map(
            json.loads,
            gzip.decompress(
                checked(
                    FIRST / "judgments.jsonl.gz", main["files"]["judgments.jsonl.gz"]
                )
            ).splitlines(),
        )
        if v["reviewer"] == "primary" and v["arm"] == "context"
    }
    res = {}
    specs = {}
    blobs = {}
    with ZipFile(
        BytesIO(checked(PRIVATE / "key/originals.zip", meta["originals"]))
    ) as imgs:
        for sp in SPLITS:
            sub = [r for r in rows if r["split"] == sp]
            val = reduce_cases(sub, votes)
            val["repeat_agreement"] = {
                field: agreement(
                    [
                        (votes[r["id"], "full"][field], original[r["id"]][field])
                        for r in sub
                    ]
                )
                for field in ("fidelity", "stopped_whole")
            }
            val["identical_replies"] = sum(
                canon(r["arms"]["relay"]["text"]) == canon(r["arms"]["full"]["text"])
                for r in sub
            )
            res[sp] = val
            specs[sp] = {}
            for label, id_ in val["first"].items():
                if id_ is None:
                    specs[sp][label] = None
                    continue
                r = by_id[id_]
                members = {}
                for k, sha in [("source", r["source"])] + [
                    (k, r["arms"][k]["png"]) for k in MODES
                ]:
                    member = f"{sp}/{label}/{k}.png"
                    blobs[member] = imgs.read(sha + ".png")
                    require(
                        sha256(blobs[member]).hexdigest() == sha, "Damaged specimen"
                    )
                    members[k] = member
                specs[sp][label] = dict(
                    case=r, members=members, votes={k: votes[id_, k] for k in MODES}
                )
    audit.save(PUB / "ballot.json", ballot_blob)
    audit.save(PUB / "mapping.json", audit.encode(key))
    audit.save(PUB / "packet.json", audit.encode(packet))
    audit.save(PUB / "judgments.jsonl.gz", gzip_jsonl(votes.values()))
    audit.save(PUB / "specimens.json", audit.encode(specs))
    audit.save(PUB / "specimens.zip", zip_bytes(blobs))
    report = dict(
        splits=res,
        pooled_delta=sum(v["delta"] for v in res.values()) / 2,
        ballot_sha256=ballot_sha,
        files={
            n: audit.hashfile(PUB / n)
            for n in (
                "judgments.jsonl.gz",
                "specimens.json",
                "specimens.zip",
                "packet_seal.json",
            )
        },
    )
    audit.save(PUB / "result.json", audit.encode(report))
    print(audit.hashfile(PUB / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    deploy = subs.add_parser("mask")
    deploy.add_argument("--relay-sha256", required=True)
    deploy.add_argument("--primary-sha256", required=True)
    submit = subs.add_parser("join")
    submit.add_argument("--ballot-sha256", required=True)
    args = p.parse_args()
    if args.mode == "mask":
        mask(args.relay_sha256, args.primary_sha256)
    else:
        join(args.ballot_sha256)
