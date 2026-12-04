"""Verify two German ballots, recount visible responses and retain paired examples."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np

from scripts import assess_visual_usage as audit
from scripts.reserve_tla_glossary_assessment import (
    ARMS,
    NATIVE,
    QWEN,
    PUB,
    SPLITS,
    checked,
    require,
)
from scripts.review_tla_translation import ROLES, canon, zip_bytes
from scripts.score_classical_evidence import agreement
from scripts.score_tla_glossary_assessment import PRIVATE
from scripts.score_tla_translation import gzip_jsonl


def natural(stop):
    return stop in ("eos", "end_of_template")


def score_ballot(role, external, seal, rows):
    folder = PRIVATE / role
    ballot = json.loads(checked(folder / "ballot.json", external))
    meta = seal["packets"][role]
    packet = json.loads(checked(folder / "packet.json", meta["packet"]))
    key = json.loads(checked(PRIVATE / "keys" / (role + ".json"), meta["key"]))
    require(
        ballot["packet_sha256"] == meta["packet"]
        and ballot["reviewer"]
        and ballot["familiarity"]
        and audit.hashfile(folder / "images.zip")
        == packet["images_sha256"]
        == meta["images"],
        "Unauthenticated ballot or packet",
    )
    # Reconstruct arm membership from visible text and original source, independently of the mask key.
    groups = defaultdict(list)
    for row in rows:
        for arm, out in row["arms"].items():
            groups[row["source"], canon(out["text"])].append((row, arm, out))
    votes = {}
    seen = set()
    for card, v in zip(packet["cards"], ballot["votes"], strict=True):
        ident = card["id"]
        require(
            ident == v["id"]
            and ident not in seen
            and v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and isinstance(v["intelligible"], bool)
            and isinstance(v["uncertain"], bool)
            and v["reason"].strip(),
            "Invalid vote",
        )
        seen.add(ident)
        matched = groups.pop((card["source_png"], card["answer"]))
        require(
            {r["id"] for r, arm, out in matched} == {key[ident]["id"]}
            and {arm for r, arm, out in matched} == set(key[ident]["arms"]),
            "Independent mask reconstruction disagrees",
        )
        for row, arm, out in matched:
            require(
                [s["text"] for s in card["references"]]
                == list(dict.fromkeys(canon(e["text"]) for e in row["references"])),
                "Incorrect references",
            )
            votes[row["id"], arm] = dict(
                id=row["id"],
                component=row["component"],
                split=row["split"],
                arm=arm,
                png=out["png"],
                stop=out["stop"],
                stored_fit_wording=out["stored_fit_wording"],
                reviewer=role,
                card=ident,
                **{
                    k: v[k] for k in ("fidelity", "intelligible", "uncertain", "reason")
                },
                stopped_whole=bool(
                    card["answer"]
                    and v["intelligible"]
                    and v["fidelity"] == "whole"
                    and natural(out["stop"])
                ),
            )
    require(
        not groups and seen == set(key) and len(votes) == len(rows) * len(ARMS),
        "Incomplete reconstruction",
    )
    return votes, packet, key


def paired(rows, votes, arm):
    fields = ["neither", "losses", "gains", "common"]
    counts = dict.fromkeys(fields, 0)
    diffs = []
    for row in sorted(rows, key=lambda r: r["component"].encode()):
        yes = votes[row["id"], "context"]["stopped_whole"]
        other = votes[row["id"], arm]["stopped_whole"]
        counts[fields[2 * int(yes) + int(other)]] += 1
        diffs.append(int(yes) - int(other))
    require(
        len(diffs) == len({row["component"] for row in rows}) and diffs,
        "Repeated or empty components",
    )
    rng = np.random.Generator(np.random.PCG64(20261209))
    draws = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
    return dict(
        counts=counts,
        n=len(rows),
        delta=sum(diffs) / len(diffs),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def summarize(rows, votes):
    counts = {}
    for arm in ARMS:
        values = [votes[r["id"], arm] for r in rows]
        counts[arm] = dict(
            n=len(values),
            fidelity=Counter(v["fidelity"] for v in values),
            stopped_whole=sum(v["stopped_whole"] for v in values),
            partial_or_whole=sum(v["fidelity"] in ("partial", "whole") for v in values),
            uncertain=sum(v["uncertain"] for v in values),
            stops=Counter(v["stop"] for v in values),
            entire_fit_wording=sum(v["stored_fit_wording"] for v in values),
            stopped_whole_fit_wording=sum(
                v["stored_fit_wording"] and v["stopped_whole"] for v in values
            ),
        )
    comparisons = {arm: paired(rows, votes, arm) for arm in ARMS[1:]}
    ordered = sorted(rows, key=lambda r: (r["corpus"].encode(), r["row"], r["id"]))
    first = {}
    for name in ("first_gain", "first_loss", "first_partial"):
        for r in ordered:
            yes, no = (votes[r["id"], arm] for arm in ("context", "focal"))
            if {
                "first_gain": yes["stopped_whole"] and not no["stopped_whole"],
                "first_loss": no["stopped_whole"] and not yes["stopped_whole"],
                "first_partial": yes["fidelity"] == "partial",
            }[name]:
                first[name] = r["id"]
                break
        else:
            first[name] = None
    return dict(
        arms=counts,
        paired=comparisons,
        first=first,
        passes=all(
            comparisons[arm]["delta"] > 0 for arm in ("focal", "exchanged", "none")
        ),
    )


def join(primary_sha, secondary_sha):
    require(primary_sha != secondary_sha, "Ballots must have independent seals")
    seal = audit.read(PUB / "packets.json")
    rows = list(
        map(
            json.loads,
            gzip.decompress(
                checked(PUB / "records.jsonl.gz", seal["records"])
            ).splitlines(),
        )
    )
    entry = {r["id"]: r for r in rows}
    ballots = {}
    joined = []
    summaries = {}
    card_ids = set()
    for role, external in zip(ROLES, (primary_sha, secondary_sha), strict=True):
        votes, packet, key = score_ballot(role, external, seal, rows)
        require(card_ids.isdisjoint(key), "Duplicate reviewer mask")
        card_ids.update(key)
        ballots[role] = votes
        summaries[role] = {
            sp: summarize([r for r in rows if r["split"] == sp], votes) for sp in SPLITS
        }
        joined.extend(votes.values())
        audit.save(
            PUB / (role + ".ballot.json"),
            checked(PRIVATE / role / "ballot.json", external),
        )
        audit.save(PUB / (role + ".packet.json"), audit.encode(packet))
        audit.save(PUB / (role + ".mapping.json"), audit.encode(key))
    agree = {}
    specs = {}
    members = {}
    recount = {}
    for sp, prefix in SPLITS.items():
        ids = [r["id"] for r in rows if r["split"] == sp]
        unique = {}
        for id_ in ids:
            for arm in ARMS:
                x, y = (ballots[role][id_, arm] for role in ROLES)
                unique[x["card"], y["card"]] = (x, y)
        agree[sp] = {}
        for name, fn in (
            ("fidelity", lambda v: v["fidelity"]),
            ("whole", lambda v: v["fidelity"] == "whole"),
        ):
            agree[sp][name] = agreement([(fn(x), fn(y)) for x, y in unique.values()])
        # Set arithmetic independently checks the paired cells and primary decision.
        recount[sp] = {}
        for role in ROLES:
            hits = {
                arm: {id_ for id_ in ids if ballots[role][id_, arm]["stopped_whole"]}
                for arm in ARMS
            }
            for arm in ARMS[1:]:
                c, f = hits["context"], hits[arm]
                require(
                    summaries[role][sp]["paired"][arm]["counts"]
                    == dict(
                        common=len(c & f),
                        gains=len(c - f),
                        losses=len(f - c),
                        neither=len(set(ids) - (c | f)),
                    ),
                    "Paired recount mismatch",
                )
            recount[sp][role] = {arm: len(v) for arm, v in hits.items()}
        specs[sp] = {}
        with ZipFile(NATIVE / (prefix + "pixels.zip")) as nz, ZipFile(
            QWEN / (prefix + "pixels.zip")
        ) as qz:
            for label, id_ in summaries["primary"][sp]["first"].items():
                if id_ is None:
                    specs[sp][label] = None
                    continue
                r = entry[id_]
                addresses = {}
                for name, source, sha in [("source", nz, r["source"])] + [
                    (arm, qz, r["arms"][arm]["png"]) for arm in ("context", "focal")
                ]:
                    member = sp + "/" + label + "/" + name + ".png"
                    blob = source.read(sha + ".png")
                    require(sha256(blob).hexdigest() == sha, "Specimen mismatch")
                    members[member] = blob
                    addresses[name] = member
                specs[sp][label] = dict(
                    id=id_,
                    component=r["component"],
                    corpus=r["corpus"],
                    row=r["row"],
                    references=r["references"],
                    files=addresses,
                    arms={
                        arm: dict(
                            output=r["arms"][arm],
                            votes={role: ballots[role][id_, arm] for role in ROLES},
                        )
                        for arm in ("context", "focal")
                    },
                )
    audit.save(PUB / "judgments.jsonl.gz", gzip_jsonl(joined))
    audit.save(PUB / "specimens.json", audit.encode(specs))
    audit.save(PUB / "specimens.zip", zip_bytes(members))
    audit.save(
        PUB / "recount.json",
        audit.encode(
            dict(
                stopped_whole=recount,
                all_arm_occurrences=len(joined),
                independent_visible_card_matches=len(card_ids),
            )
        ),
    )
    result = dict(
        reviewers=summaries,
        agreement=agree,
        passes=all(summaries["primary"][sp]["passes"] for sp in SPLITS),
        ballots=dict(primary=primary_sha, secondary=secondary_sha),
        files={
            n: audit.hashfile(PUB / n)
            for n in (
                "judgments.jsonl.gz",
                "packets.json",
                "records.jsonl.gz",
                "specimens.json",
                "specimens.zip",
                "recount.json",
            )
        },
    )
    audit.save(PUB / "result.json", audit.encode(result))
    print(audit.hashfile(PUB / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        p.add_argument("--" + role + "-sha256", required=True)
    opt = p.parse_args()
    join(opt.primary_sha256, opt.secondary_sha256)
