"""Mask and independently reconstruct phrase-writer and relay judgments."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import secrets
from zipfile import ZipFile

from scripts import assess_visual_usage as audit
from scripts.compare_qwen_pictured_translation import render
from scripts.reserve_tla_phrase_assessment import (
    ARMS,
    PUB,
    ROOT,
    SPLITS,
    checked,
    require,
)
from scripts.review_tla_glossary_assessment import paired
from scripts.review_tla_translation import CREDIT, ROLES, RUBRIC, canon, zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_tla_translation import gzip_jsonl

METHODS = ARMS + ("relay",)
PRIVATE = ROOT / "artifacts/masked_egyptian_reading/packet_04"


def groups(row):
    answers = defaultdict(list)
    for arm in METHODS:
        answers[canon(row["arms"][arm]["text"])].append(arm)
    return answers


def cards_for(rows, originals, seed):
    cards = []
    key = {}
    images = {}

    def put(blob):
        digest = sha256(blob).hexdigest()
        images[digest + ".png"] = blob
        return digest

    for r in rows:
        source = put(originals[r["source"]])
        refs = [
            dict(text=t, png=put(render(t)))
            for t in dict.fromkeys(canon(e["text"]) for e in r["references"])
        ]
        for t, arms in groups(r).items():
            ident = h(seed, r["id"], t)
            require(ident not in key, "Repeated opaque ID")
            key[ident] = dict(id=r["id"], arms=arms)
            cards.append(
                dict(
                    id=ident,
                    source_png=source,
                    answer=t,
                    answer_png=put(render(t)),
                    references=refs,
                )
            )
    cards.sort(key=lambda c: c["id"])
    return cards, key, images


def mask(rows, originals, exact_sha):
    require(
        len(rows) == 48
        and all(sum(r["split"] == s for r in rows) == 24 for s in SPLITS),
        "Missing review source",
    )
    all_ids = set()
    metadata = {}
    for role in ROLES:
        seed = PRIVATE / "keys" / (role + ".seed")
        if not seed.exists():
            audit.save(seed, secrets.token_bytes(32))
            seed.chmod(0o600)
        cards, key, images = cards_for(rows, originals, seed.read_bytes())
        require(all_ids.isdisjoint(key), "Reviewer masks intersect")
        all_ids.update(key)
        folder = PRIVATE / role
        audit.save(folder / "images.zip", zip_bytes(images))
        packet = dict(
            cards=cards,
            images_sha256=audit.hashfile(folder / "images.zip"),
            credit=CREDIT,
            rubric=RUBRIC,
        )
        audit.save(folder / "packet.json", audit.encode(packet))
        audit.save(PRIVATE / "keys" / (role + ".json"), audit.encode(key))
        metadata[role] = dict(
            cards=len(cards),
            images=packet["images_sha256"],
            packet=audit.hashfile(folder / "packet.json"),
            key=audit.hashfile(PRIVATE / "keys" / (role + ".json")),
        )
    audit.save(PUB / "panel_records.jsonl.gz", gzip_jsonl(rows))
    use = {r["source"] for r in rows} | {
        r["arms"][m]["png"] for r in rows for m in METHODS
    }
    audit.save(
        PRIVATE / "keys/originals.zip",
        zip_bytes({k + ".png": originals[k] for k in use}),
    )
    report = dict(
        reviewers=metadata,
        exact_sha256=exact_sha,
        records=audit.hashfile(PUB / "panel_records.jsonl.gz"),
        originals=audit.hashfile(PRIVATE / "keys/originals.zip"),
    )
    audit.save(PUB / "packet_seal.json", audit.encode(report))
    print(json.dumps(report))


def resolve(role, digest, meta, rows):
    folder = PRIVATE / role
    raw = checked(folder / "ballot.json", digest)
    ballot = json.loads(raw)
    key = json.loads(checked(PRIVATE / "keys" / (role + ".json"), meta["key"]))
    packet = json.loads(checked(folder / "packet.json", meta["packet"]))
    require(
        ballot["packet_sha256"] == meta["packet"]
        and ballot["reviewer"]
        and ballot["familiarity"]
        and audit.hashfile(folder / "images.zip")
        == packet["images_sha256"]
        == meta["images"],
        "Unbound reading",
    )
    visible = {
        (r["source"], text): (r, arms) for r in rows for text, arms in groups(r).items()
    }
    votes = {}
    ids = set()
    for c, v in zip(packet["cards"], ballot["votes"], strict=True):
        ident = c["id"]
        require(
            v["id"] == ident
            and ident not in ids
            and v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and isinstance(v["intelligible"], bool)
            and isinstance(v["uncertain"], bool)
            and v["reason"].strip(),
            "Invalid or duplicate vote",
        )
        ids.add(ident)
        row, arms = visible.pop((c["source_png"], c["answer"]))
        require(
            key[ident] == dict(id=row["id"], arms=arms)
            and [x["text"] for x in c["references"]]
            == list(dict.fromkeys(canon(e["text"]) for e in row["references"])),
            "Independently reconstructed card disagrees",
        )
        for arm in arms:
            o = row["arms"][arm]
            votes[row["id"], arm] = dict(
                id=row["id"],
                component=row["component"],
                split=row["split"],
                arm=arm,
                reviewer=role,
                png=o["png"],
                stop=o["stop"],
                status=o["status"],
                composition=o["composition"],
                verbatim_train=o["verbatim_train"],
                card=ident,
                **{
                    k: v[k] for k in ("fidelity", "intelligible", "uncertain", "reason")
                },
                stopped_whole=bool(
                    c["answer"]
                    and v["intelligible"]
                    and v["fidelity"] == "whole"
                    and o["stop"] == "eos"
                ),
            )
    require(
        not visible and ids == set(key) and len(votes) == len(METHODS) * len(rows),
        "Incomplete ballot join",
    )
    return votes, raw, key, packet


def summarize(rows, votes):
    counts = {}
    for arm in METHODS:
        vals = [votes[r["id"], arm] for r in rows]
        counts[arm] = dict(
            n=len(rows),
            stopped_whole=sum(v["stopped_whole"] for v in vals),
            visible=Counter(v["fidelity"] for v in vals),
            partial_or_whole=sum(v["fidelity"] in ("whole", "partial") for v in vals),
            uncertain=sum(v["uncertain"] for v in vals),
            stops=Counter(v["stop"] for v in vals),
            by_surface={},
        )
        for name, pred in (
            ("stored", lambda v: v["verbatim_train"]),
            (
                "new_nonempty",
                lambda v: not v["verbatim_train"] and v["stop"] != "empty",
            ),
        ):
            grp = [v for v in vals if pred(v)]
            counts[arm]["by_surface"][name] = dict(
                n=len(grp), whole=sum(v["stopped_whole"] for v in grp)
            )
    transitions = {arm: paired(rows, votes, arm) for arm in METHODS[1:]}
    by_composition = {}
    for c in sorted({votes[r["id"], "context"]["composition"] for r in rows}):
        sub = [r for r in rows if votes[r["id"], "context"]["composition"] == c]
        by_composition[c] = dict(
            n=len(sub),
            whole=sum(votes[r["id"], "context"]["stopped_whole"] for r in sub),
            paired={arm: paired(sub, votes, arm)["counts"] for arm in METHODS[1:]},
        )
    ordered = sorted(rows, key=lambda r: (r["corpus"].encode(), r["row"], r["id"]))
    first = {}
    for arm in METHODS[1:]:
        for tag, match in (("gain", (True, False)), ("loss", (False, True))):
            first[tag + "_vs_" + arm] = next(
                (
                    r["id"]
                    for r in ordered
                    if tuple(
                        votes[r["id"], k]["stopped_whole"] for k in ("context", arm)
                    )
                    == match
                ),
                None,
            )
    first["novel_whole"] = next(
        (
            r["id"]
            for r in ordered
            if votes[r["id"], "context"]["stopped_whole"]
            and not votes[r["id"], "context"]["verbatim_train"]
        ),
        None,
    )
    first["partial"] = next(
        (
            r["id"]
            for r in ordered
            if votes[r["id"], "context"]["fidelity"] == "partial"
        ),
        None,
    )
    return dict(
        arms=counts,
        paired=transitions,
        passes=all(transitions[arm]["delta"] > 0 for arm in ARMS[1:]),
        context_composition=by_composition,
        first=first,
    )


def join(primary, secondary):
    require(primary != secondary, "Repeated external ballot seal")
    meta = audit.read(PUB / "packet_seal.json")
    rows = list(
        map(
            json.loads,
            gzip.decompress(
                checked(PUB / "panel_records.jsonl.gz", meta["records"])
            ).splitlines(),
        )
    )
    ballots = {}
    summaries = {}
    ledger = []
    for role, digest in zip(ROLES, (primary, secondary), strict=True):
        votes, raw, key, packet = resolve(role, digest, meta["reviewers"][role], rows)
        ballots[role] = votes
        summaries[role] = {
            s: summarize([r for r in rows if r["split"] == s], votes) for s in SPLITS
        }
        ledger.extend(votes.values())
        audit.save(PUB / (role + ".ballot.json"), raw)
        audit.save(PUB / (role + ".mapping.json"), audit.encode(key))
        audit.save(PUB / (role + ".packet.json"), audit.encode(packet))
    specs = {}
    pixels = {}
    ag = {}
    counts = {}
    with ZipFile(
        BytesIO(checked(PRIVATE / "keys/originals.zip", meta["originals"]))
    ) as archive:
        for sp in SPLITS:
            cases = {r["id"]: r for r in rows if r["split"] == sp}
            unique = {}
            counts[sp] = {}
            for role in ROLES:
                hits = {
                    m: {id_ for id_ in cases if ballots[role][id_, m]["stopped_whole"]}
                    for m in METHODS
                }
                counts[sp][role] = {m: len(ids) for m, ids in hits.items()}
                for m in METHODS[1:]:
                    a, b = hits["context"], hits[m]
                    require(
                        summaries[role][sp]["paired"][m]["counts"]
                        == dict(
                            common=len(a & b),
                            gains=len(a - b),
                            losses=len(b - a),
                            neither=len(cases) - len(a | b),
                        ),
                        "Raw set comparison differs from paired table",
                    )
            for id_ in cases:
                for arm in METHODS:
                    x, y = (ballots[k][id_, arm] for k in ROLES)
                    require(x["card"] != y["card"], "Repeated reviewer mask")
                    unique[x["card"], y["card"]] = (x, y)
            ag[sp] = {
                metric: agreement([(f(x), f(y)) for x, y in unique.values()])
                for metric, f in (
                    ("fidelity", lambda v: v["fidelity"]),
                    ("whole", lambda v: v["fidelity"] == "whole"),
                )
            }
            specs[sp] = {}
            for label, id_ in summaries["primary"][sp]["first"].items():
                if id_ is None:
                    specs[sp][label] = None
                    continue
                r = cases[id_]
                other = label.split("_vs_")[-1]
                methods = ("context", other) if other in METHODS else ("context",)
                addresses = {}
                for m, digest in [("source", r["source"])] + [
                    (m, r["arms"][m]["png"]) for m in methods
                ]:
                    dest = f"{sp}/{label}/{m}.png"
                    blob = archive.read(digest + ".png")
                    require(sha256(blob).hexdigest() == digest, "Wrong specimen bytes")
                    pixels[dest] = blob
                    addresses[m] = dest
                specs[sp][label] = dict(
                    id=id_,
                    component=r["component"],
                    source=r["source"],
                    references=r["references"],
                    members=addresses,
                    arms={
                        m: dict(
                            output=r["arms"][m],
                            votes={role: ballots[role][id_, m] for role in ROLES},
                        )
                        for m in methods
                    },
                )
    audit.save(PUB / "judgments.jsonl.gz", gzip_jsonl(ledger))
    audit.save(
        PUB / "recount.json",
        audit.encode(dict(stopped_whole=counts, arm_votes=len(ledger))),
    )
    audit.save(PUB / "specimens.zip", zip_bytes(pixels))
    audit.save(PUB / "specimens.json", audit.encode(specs))
    audit.save(
        PUB / "result.json",
        audit.encode(
            dict(
                reviewers=summaries,
                agreement=ag,
                primary_passes=all(summaries["primary"][s]["passes"] for s in SPLITS),
                ballots=dict(primary=primary, secondary=secondary),
                files={
                    n: audit.hashfile(PUB / n)
                    for n in (
                        "exact.json",
                        "packet_seal.json",
                        "judgments.jsonl.gz",
                        "specimens.json",
                        "specimens.zip",
                        "recount.json",
                    )
                },
            )
        ),
    )
    print(audit.hashfile(PUB / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ROLES:
        p.add_argument("--" + k + "-sha256", required=True)
    opt = p.parse_args()
    join(opt.primary_sha256, opt.secondary_sha256)
