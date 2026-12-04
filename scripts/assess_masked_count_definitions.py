"""Authenticate and blindly grade a new family panel of native count definitions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import secrets

import numpy as np
from ilm import definition_count as native, derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import (
    affix_definition_data as old,
    masked_count_definition_data as data,
)
from scripts.reserve_masked_count_assessment import EVID, OUT, ROOT, PROTOCOL, REG
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    SPLITS,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)
from scripts.review_tla_translation import zip_bytes
from scripts.review_visual_derivative import RUBRIC, ROLES
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_derivative_heads import verified
from scripts.score_visual_derivative import verified_archive, zipped_rows

ARMS = ("infill", "left", "autoregressive")
NATIVE = EVID / "masked_count_definition"
PRIVATE = Path("artifacts/fresh_count_definition_readings")
RES = "d16160b394fa70f6cfc15a0dffeeaab82883cde57db3c4cef59ac700da398308"


def qualification(pin):
    require(
        file_sha(OUT / "reservation.json") == RES
        and file_sha(ROOT / "availability.json") == pin,
        "Invalid source qualification or assessment reservation",
    )
    src = read(OUT / "reservation.json")
    avail = read(ROOT / "availability.json")
    require(
        src["sources_sha256"]
        == avail["sources_sha256"]
        == file_sha(ROOT / "sources.json"),
        "Changed source population",
    )
    by_id = {r["id"]: r for r in avail["cases"]}
    require(
        len(by_id) == len(avail["cases"]) == 48
        and set(by_id) == {r["id"] for r in src["cases"]},
        "Unavailable or repeated source",
    )
    counts = {}
    for s in SPLITS:
        chosen = [r for r in src["cases"] if r["split"] == s]
        for r in chosen:
            require(
                all(r[k] == by_id[r["id"]][k] for k in ("group", "split", "ordinal")),
                "Qualification address differs",
            )
        n = sum(by_id[r["id"]]["available"] for r in chosen)
        require(
            len(chosen) == 24 and avail["counts"][s]["verified"] == n,
            "Changed coverage",
        )
        counts[s] = n
    require(
        all(n >= 16 for n in counts.values()) == avail["qualified"],
        "Qualification decision differs",
    )
    receipt = dict(
        availability=pin,
        reservation=RES,
        protocol=REG,
        verified=counts,
        qualified=avail["qualified"],
    )
    save(OUT / "qualification.json", encode(receipt))
    return receipt


def check_trace(a, v):
    tokens = v["text"].split()
    length = v["planned_length"]
    positions = [item["position"] for item in v["trace"]]
    require(
        v["stop"] == "length_complete"
        and 1 <= length <= 47
        and v["length"] == length == len(tokens)
        and sorted(positions) == list(range(length))
        and 0 < v["length_probability"] <= 1,
        "Incomplete canvas",
    )
    if a == "left":
        require(positions == list(range(length)), "Non-left slot on left route")
    for t in v["trace"]:
        require(
            native.key(tokens[t["position"]]).hex() == t["key"]
            and 0 < t["probability"] <= 1,
            "Frozen slot does not reconstruct native word",
        )


def prepare(native_pin, avail_pin):
    status = qualification(avail_pin)
    require(status["qualified"], "Both splits need 16 verified meanings")
    seal = verified(NATIVE / "freeze.json", native_pin)
    for f, pin in (
        (OUT / "reservation.json", RES),
        (PROTOCOL, REG),
        (ROOT / "availability.json", avail_pin),
    ):
        require(seal["bindings"].get(str(f)) == pin, "Missing bound input " + str(f))
    require(
        {"emissions.jsonl.gz", "pixels.zip", "cost.json"} <= set(seal["files"])
        and "models/masked_count_definition/fit.json" in seal["bindings"],
        "Incomplete native release",
    )
    sources = [r for s in SPLITS for r in data.inputs(s)]
    images = verified_archive(NATIVE / "pixels.zip")
    rows = []
    used = set()
    for src, r in zip(sources, read_rows(NATIVE / "emissions.jsonl.gz"), strict=True):
        require(
            all(src[k] == r[k] for k in ("id", "group", "ordinal", "split", "source"))
            and src["png"] == images[r["source"]] == source_bytes(src),
            "Input or order differs",
        )
        used.add(r["source"])
        arms = r["arms"]
        require(set(arms) == set(ARMS), "Wrong methods")
        for a, v in arms.items():
            used.add(v["png"])
            require(
                images[v["png"]] == ink.answer(v["text"])
                and ink.read_answer(images[v["png"]]) == v["text"]
                and v["length"] == len(v["text"].split()),
                "Answer byte or length mismatch",
            )
            if a == "autoregressive":
                require(v["stop"] in ("cap", "eos", "empty"), "Wrong AR stop")
            else:
                check_trace(a, v)
        require(
            arms["infill"]["planned_length"] == arms["left"]["planned_length"]
            and arms["infill"]["length_probability"]
            == arms["left"]["length_probability"],
            "Unmatched canvas lengths",
        )
        rows.append(
            dict(
                id=r["id"],
                split=r["split"],
                group=r["group"],
                ordinal=r["ordinal"],
                rank=src["rank"],
                source=r["source"],
                fields={k: src[k] for k in FIELDS},
                arms={
                    a: {k: v[k] for k in ("png", "text", "length", "stop")}
                    for a, v in arms.items()
                },
            )
        )
    require(used == set(images), "Unexpected native image")
    # First derivative-reference access occurs after the complete two-fold native audit.
    refs = {r["id"]: r for s in SPLITS for r in data.references(s, native_pin)}
    require(set(refs) == {r["id"] for r in rows}, "Reference availability differs")
    fit = {t for r in old.train() for t in r["definitions"]}
    eligible = {t for t in fit if 1 <= len(t.split()) <= 47}
    vocabs = {
        a: {w for t in ts for w in t.split()}
        for a, ts in (("canvas", eligible), ("ar", fit))
    }
    for r in rows:
        ref = refs[r["id"]]
        require(
            ref["available"] == bool(ref["definitions"])
            and len(ref["definitions"]) == len(ref["addresses"]),
            "Mismatch of verified senses and addresses",
        )
        r.update(
            available=ref["available"],
            references=ref["definitions"],
            addresses=ref["addresses"],
        )
        visible = set(" ".join(r["fields"].values()).split())
        for a, v in r["arms"].items():
            t = v["text"]
            bank = fit if a == "autoregressive" else eligible
            vocab = vocabs["ar" if a == "autoregressive" else "canvas"]
            tokens = set(t.split())
            v.update(
                fit_verbatim=t in bank,
                base_verbatim=t == r["fields"]["base_gloss"],
                source_field_verbatim=t in r["fields"].values(),
                reference_verbatim=t in ref["definitions"],
                words_unseen_in_fit=sorted(tokens - vocab),
                unseen_on_source=sorted((tokens - vocab) & visible),
                unseen_outside_source=sorted(tokens - vocab - visible),
            )
    for s in SPLITS:
        require(
            sum(r["available"] for r in rows if r["split"] == s)
            == status["verified"][s],
            "Coverage drift after target join",
        )
    save(PRIVATE / "keys/rows.jsonl.gz", zipped_rows(rows))
    reviewers = {}
    for role in ROLES:
        keypath = PRIVATE / "keys" / (role + ".seed")
        if not keypath.exists():
            save(keypath, secrets.token_bytes(32))
            keypath.chmod(0o600)
        seed = keypath.read_bytes()
        cards = []
        mapping = {}
        members = {}
        for r in rows:
            if not r["available"]:
                continue
            groups = defaultdict(list)
            for a, v in r["arms"].items():
                groups[v["png"]].append(a)
            for png, assigned in groups.items():
                cid = h(seed, r["id"], png)
                mapping[cid] = dict(id=r["id"], arms=assigned)
                for d in (r["source"], png):
                    members[d + ".png"] = images[d]
                cards.append(
                    dict(
                        id=cid,
                        source_png=r["source"],
                        answer_png=png,
                        **r["fields"],
                        references=r["references"],
                        answer=r["arms"][assigned[0]]["text"],
                    )
                )
        require(len(mapping) == len(cards), "Card collision")
        path = PRIVATE / role
        save(path / "images.zip", zip_bytes(members))
        save(
            path / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda c: c["id"]),
                    images_sha256=file_sha(path / "images.zip"),
                    rubric=RUBRIC,
                    credit="English Wiktionary contributors via Kaikki/Wiktextract (CC BY-SA/GFDL); base clues from Princeton WordNet.",
                )
            ),
        )
        keyfile = PRIVATE / "keys" / (role + ".json")
        save(keyfile, encode(mapping))
        reviewers[role] = dict(
            cards=len(cards),
            packet=file_sha(path / "packet.json"),
            images=file_sha(path / "images.zip"),
            mapping=file_sha(keyfile),
        )
    save(
        OUT / "packet_seal.json",
        encode(
            dict(
                native=native_pin,
                qualification=file_sha(OUT / "qualification.json"),
                rows=file_sha(PRIVATE / "keys/rows.jsonl.gz"),
                reviewers=reviewers,
            )
        ),
    )
    print(reviewers)


def score(rows, scores):
    valid = sorted((r for r in rows if r["available"]), key=lambda r: r["group"])
    require(len({r["group"] for r in valid}) == len(valid), "Repeated verified family")
    arms = {}
    pairs = {}
    examples = {}
    for a in ARMS:
        grades = [scores[r["id"], a] for r in valid]
        arms[a] = dict(
            stopped_whole=sum(v["stopped_whole"] for v in grades),
            visible=Counter(v["fidelity"] for v in grades),
            stops_all=Counter(r["arms"][a]["stop"] for r in rows),
            uncertain=sum(v["uncertain"] for v in grades),
            unsupported=sum(v["unsupported"] for v in grades),
            originality={},
        )
        for k in (
            "fit_verbatim",
            "base_verbatim",
            "source_field_verbatim",
            "reference_verbatim",
            "unseen_on_source",
            "unseen_outside_source",
        ):
            selected = [r for r in valid if r["arms"][a][k]]
            arms[a]["originality"][k] = dict(
                n=len(selected),
                stopped_whole=sum(
                    scores[r["id"], a]["stopped_whole"] for r in selected
                ),
            )
        if a != "infill":
            joint = [
                (
                    scores[r["id"], "infill"]["stopped_whole"],
                    scores[r["id"], a]["stopped_whole"],
                )
                for r in valid
            ]
            d = np.array([int(x) - int(y) for x, y in joint])
            draws = (
                np.random.default_rng(20261216)
                .choice(d, (10000, len(d)), replace=True)
                .mean(1)
            )
            pairs[a] = dict(
                both=joint.count((True, True)),
                gain=joint.count((True, False)),
                loss=joint.count((False, True)),
                neither=joint.count((False, False)),
                mean=float(d.mean()),
                interval=np.percentile(draws, [2.5, 97.5]).tolist(),
            )

    def example(r, names):
        return dict(
            id=r["id"],
            group=r["group"],
            rank=r["rank"],
            source=r["source"],
            fields=r["fields"],
            references=r["references"],
            addresses=r["addresses"],
            answers={a: r["arms"][a] for a in names},
            votes={a: scores[r["id"], a] for a in names},
        )

    ordered = sorted(valid, key=lambda r: r["rank"])
    for a in ARMS:
        for hit, tag in ((True, "first_whole"), (False, "first_failure")):
            examples[a + "_" + tag] = next(
                (
                    example(r, [a])
                    for r in ordered
                    if scores[r["id"], a]["stopped_whole"] == hit
                ),
                None,
            )
        if a == "infill":
            continue
        for x, y, tag in (
            (True, False, "first_gain_vs_"),
            (False, True, "first_loss_vs_"),
        ):
            examples[tag + a] = next(
                (
                    example(r, ("infill", a))
                    for r in ordered
                    if scores[r["id"], "infill"]["stopped_whole"] == x
                    and scores[r["id"], a]["stopped_whole"] == y
                ),
                None,
            )
    return dict(
        enrolled=len(rows),
        verified=len(valid),
        ungraded=len(rows) - len(valid),
        arms=arms,
        paired=pairs,
        passes=all(v["interval"][0] > 0 for v in pairs.values()),
    ), examples


def join(primary, secondary):
    seal = read(OUT / "packet_seal.json")
    source = PRIVATE / "keys/rows.jsonl.gz"
    require(
        primary != secondary and file_sha(source) == seal["rows"],
        "Changed case ledger or repeated ballot",
    )
    rows = read_rows(source)
    lookup = {r["id"]: r for r in rows}
    reviews = {}
    spec = {}
    cards_by_role = {}
    judged = []
    for role, pin in zip(ROLES, (primary, secondary), strict=True):
        path = PRIVATE / role
        keyfile = PRIVATE / "keys" / (role + ".json")
        rs = seal["reviewers"][role]
        for f, d in (
            (path / "ballot.json", pin),
            (path / "packet.json", rs["packet"]),
            (path / "images.zip", rs["images"]),
            (keyfile, rs["mapping"]),
        ):
            require(file_sha(f) == d, "Wrong sealed ballot material")
        ballot = read(path / "ballot.json")
        packet = read(path / "packet.json")
        mapping = read(keyfile)
        require(
            ballot["packet_sha256"] == rs["packet"]
            and ballot["familiarity"]
            and ballot["reviewer"],
            "Unbound ballot",
        )
        scores = {}
        cards_by_role[role] = {}
        for c, v in zip(packet["cards"], ballot["votes"], strict=True):
            m = mapping.pop(c["id"])
            r = lookup[m["id"]]
            png = c["answer_png"]
            names = [a for a in ARMS if r["arms"][a]["png"] == png]
            require(
                v["id"] == c["id"]
                and set(names) == set(m["arms"])
                and c["source_png"] == r["source"]
                and c["references"] == r["references"]
                and c["answer"] == r["arms"][names[0]]["text"]
                and all(c[k] == r["fields"][k] for k in FIELDS),
                "Bad mask join",
            )
            require(
                v["fidelity"] in ("whole", "partial", "none", "ungradable")
                and v["reason"].strip()
                and all(
                    isinstance(v[k], bool)
                    for k in ("uncertain", "specific", "standalone", "unsupported")
                ),
                "Invalid grade",
            )
            whole = v["fidelity"] == "whole"
            require(
                not whole
                or (
                    c["answer"]
                    and v["standalone"]
                    and v["specific"]
                    and not v["unsupported"]
                ),
                "Inconsistent whole",
            )
            cards_by_role[role][r["split"], r["id"], png] = v["fidelity"]
            for a in names:
                stop = r["arms"][a]["stop"]
                scores[r["id"], a] = dict(
                    v,
                    card=v["id"],
                    id=r["id"],
                    group=r["group"],
                    split=r["split"],
                    arm=a,
                    png=png,
                    stop=stop,
                    reviewer=role,
                    stopped_whole=whole
                    and stop == ("eos" if a == "autoregressive" else "length_complete"),
                )
        require(
            not mapping
            and len(scores) == len(ARMS) * sum(r["available"] for r in rows),
            "Vote coverage differs",
        )
        splits = {}
        spec[role] = {}
        for s in SPLITS:
            splits[s], spec[role][s] = score(
                [r for r in rows if r["split"] == s], scores
            )
        reviews[role] = dict(
            ballot=pin,
            familiarity=ballot["familiarity"],
            splits=splits,
            passes=all(f["passes"] for f in splits.values()),
        )
        judged.extend(scores.values())
    require(
        cards_by_role["primary"].keys() == cards_by_role["secondary"].keys(),
        "Review cards differ",
    )
    agreed = {
        s: agreement(
            [
                tuple(cards_by_role[role][key] for role in ROLES)
                for key in cards_by_role["primary"]
                if key[0] == s
            ]
        )
        for s in SPLITS
    }

    # Publisher answers and free-form ballot explanations remain in the private packet.
    def public_vote(v):
        return {k: value for k, value in v.items() if k != "reason"} | {
            "reason_sha256": sha(v["reason"].encode())
        }

    def reference_addresses(r):
        allowed = {
            "line",
            "sense",
            "gloss",
            "utf8_sha256",
            "template_indices",
            "original_word_rows",
            "etymology_number",
            "pos",
        }
        return [
            [{k: v for k, v in address.items() if k in allowed} for address in group]
            for group in r["addresses"]
        ]

    def public_row(r):
        return {
            k: v for k, v in r.items() if k not in ("references", "addresses", "votes")
        } | dict(
            reference_sha256=[sha(t.encode()) for t in r["references"]],
            addresses=reference_addresses(r),
        )

    save(OUT / "judgments.jsonl.gz", zipped_rows([public_vote(v) for v in judged]))
    save(OUT / "scores.jsonl.gz", zipped_rows([public_row(r) for r in rows]))
    save(PRIVATE / "keys/specimens.json", encode(spec))
    for role in ROLES:
        for split_specimens in spec[role].values():
            for k, r in list(split_specimens.items()):
                if r is not None:
                    split_specimens[k] = public_row(r) | {
                        "votes": {a: public_vote(v) for a, v in r["votes"].items()}
                    }
    save(OUT / "specimens.json", encode(spec))
    result = dict(
        native=seal["native"],
        passes=reviews["primary"]["passes"],
        reviewers=reviews,
        agreement=agreed,
        files={
            str(p.relative_to(OUT)): file_sha(p)
            for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.name not in ("result.json", "recount.json")
        },
    )
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"), result["passes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("qualify").add_argument("avail")
    m = sub.add_parser("mask")
    m.add_argument("native")
    m.add_argument("avail")
    j = sub.add_parser("join")
    j.add_argument("primary")
    j.add_argument("secondary")
    args = p.parse_args()
    if args.step == "qualify":
        print(qualification(args.avail))
    elif args.step == "mask":
        prepare(args.native, args.avail)
    else:
        join(args.primary, args.secondary)
