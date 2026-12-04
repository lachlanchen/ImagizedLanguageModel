"""Authenticate the internal count writer, mask complete English definitions, and restore sealed votes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import secrets

import numpy as np

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_definition_count_assessment import DATA, OUT, PROTOCOL
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    SPLITS,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)
from scripts.review_tla_translation import zip_bytes
from scripts.review_visual_derivative import RUBRIC
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_derivative_heads import verified
from scripts.score_visual_derivative import verified_archive, words, zipped_rows

NATIVE = OUT.with_name("definition_count_writer")
PRIVATE = Path("artifacts/count_definition_panels")
ARMS = ("ordered", "bag", "exchanged", "plain", "base")
ROLES = ("primary", "secondary")


def authenticate(native_pin, reservation_pin):
    from scripts.etym import definition_count_data as data

    reservation_file = OUT / "reservation.json"
    require(file_sha(reservation_file) == reservation_pin, "Wrong enrollment")
    res = read(reservation_file)
    native = verified(NATIVE / "freeze.json", native_pin)
    for path, pin in (
        (DATA / "preparation.json", res["preparation_sha256"]),
        (reservation_file, reservation_pin),
    ):
        require(
            native["bindings"].get(str(path)) == pin and file_sha(path) == pin,
            "Wrong bound input: " + str(path),
        )
    require(
        "models/definition_count_writer/fit.json" in native["bindings"]
        and file_sha(PROTOCOL) == res["protocol_sha256"],
        "Unbound terminal model or changed assessment protocol",
    )
    rows = []
    images = {}
    for s in SPLITS:
        names = [s + ".emissions.jsonl.gz", s + ".pixels.zip"]
        require(set(names) <= set(native["files"]), "Incomplete native archive")
        cases = read_rows(NATIVE / names[0])
        pixels = verified_archive(NATIVE / names[1])
        sources = list(data.sources(s))
        for sel, r in zip(res["cases"][s], cases, strict=True):
            i = sel["ordinal"]
            src = sources[i]
            require(
                all(src[k] == r[k] == sel[k] for k in ("id", "group", "source")),
                "Wrong panel order",
            )
            donor = next(
                sources[(i + j) % len(sources)]
                for j in range(1, len(sources))
                if sources[(i + j) % len(sources)]["group"] != r["group"]
            )
            changed = dict(src, base_gloss=donor["base_gloss"])
            for key, field in ((src, "source"), (changed, "exchanged_source")):
                require(
                    pixels[r[field]] == source_bytes(key),
                    "Wrong original or exchanged picture",
                )
            require(
                donor["id"] == r["donor_id"] and set(r["arms"]) == set(ARMS),
                "Wrong donor or arm set",
            )
            for a, v in r["arms"].items():
                raw = pixels[v["png"]]
                require(
                    ink.read_answer(raw) == v["text"]
                    and sha(ink.answer(v["text"])) == v["png"]
                    and v["length"] == len(v["text"].split())
                    and v["stop"] in ("eos", "cap", "empty"),
                    "Malformed answer",
                )
                if a == "base":
                    require(
                        v["text"] == src["base_gloss"] and v["stop"] == "eos",
                        "Wrong base control",
                    )
                images[v["png"]] = raw
            images[r["source"]] = pixels[r["source"]]
            rows.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    source=r["source"],
                    split=s,
                    ordinal=i,
                    fields={k: src[k] for k in FIELDS},
                    donor_id=donor["id"],
                    donor_gloss=donor["base_gloss"],
                    arms={
                        a: {k: v[k] for k in ("text", "png", "stop", "length")}
                        for a, v in r["arms"].items()
                    },
                )
            )
    # Both complete sets of original inputs, answers and donor images have now passed.
    train_texts = {t for r in data.train() for t in r["definitions"]}
    train_words = {w for t in train_texts for w in words(t)}
    for s in SPLITS:
        targets = {r["id"]: r["definitions"] for r in data.references(s, native_pin)}
        for r in (r for r in rows if r["split"] == s):
            r["references"] = targets[r["id"]]
            require(
                r["references"] and all(r["references"]), "Missing authentic senses"
            )
            for a, v in r["arms"].items():
                text = v["text"]
                tokens = words(text)
                w = set(tokens)
                actual_fields = dict(r["fields"])
                if a == "exchanged":
                    actual_fields["base_gloss"] = r["donor_gloss"]
                inputs = set(words(" ".join(actual_fields.values())))
                recipient = set(words(" ".join(r["fields"].values())))
                v.update(
                    fit_verbatim=text in train_texts,
                    base_verbatim=text == r["fields"]["base_gloss"],
                    donor_verbatim=text == r["donor_gloss"],
                    reference_verbatim=text in r["references"],
                    words=len(tokens),
                    tokens_in_presented_source=sum(t in inputs for t in tokens),
                    tokens_in_recipient_source=sum(t in recipient for t in tokens),
                    outside_fit_words=sorted(w - train_words),
                    outside_fit_and_source_words=sorted(w - train_words - inputs),
                )
    return rows, images


def groups(row):
    ans = defaultdict(list)
    for arm in ARMS:
        ans[row["arms"][arm]["png"]].append(arm)
    return ans


def mask(native_pin, reservation_pin):
    rows, images = authenticate(native_pin, reservation_pin)
    save(PRIVATE / "keys/rows.jsonl.gz", zipped_rows(rows))
    reviewers = {}
    previous = set()
    for role in ROLES:
        path = PRIVATE / role
        seedfile = PRIVATE / "keys" / (role + ".seed")
        if not seedfile.exists():
            save(seedfile, secrets.token_bytes(32))
            seedfile.chmod(0o600)
        seed = seedfile.read_bytes()
        cards = []
        key = {}
        for r in rows:
            for png, arms in groups(r).items():
                cid = h(seed, r["id"], png)
                cards.append(
                    dict(
                        id=cid,
                        **r["fields"],
                        source_png=r["source"],
                        answer_png=png,
                        answer=r["arms"][arms[0]]["text"],
                        references=r["references"],
                    )
                )
                key[cid] = dict(id=r["id"], arms=arms)
        require(len(cards) == len(key) and previous.isdisjoint(key), "Mask collision")
        previous.update(key)
        cards.sort(key=lambda c: c["id"])
        save(path / "images.zip", zip_bytes({k + ".png": v for k, v in images.items()}))
        save(
            path / "packet.json",
            encode(
                dict(
                    cards=cards,
                    images_sha256=file_sha(path / "images.zip"),
                    rubric=RUBRIC,
                    credit="Princeton WordNet 3.0 definitions. English Wiktionary contributors via Kaikki (CC BY-SA 4.0) and recorded LKT morphological links.",
                )
            ),
        )
        addr = PRIVATE / "keys" / (role + ".json")
        save(addr, encode(key))
        reviewers[role] = dict(
            cards=len(cards),
            packet=file_sha(path / "packet.json"),
            images=file_sha(path / "images.zip"),
            key=file_sha(addr),
        )
    receipt = dict(
        native=native_pin,
        reservation=reservation_pin,
        reviewers=reviewers,
        rows=file_sha(PRIVATE / "keys/rows.jsonl.gz"),
    )
    save(OUT / "packet_seal.json", encode(receipt))
    print(reviewers)


def resolve(role, pin, seal, rows):
    folder = PRIVATE / role
    path = PRIVATE / "keys" / (role + ".json")
    for f, d in (
        (folder / "ballot.json", pin),
        (folder / "packet.json", seal["packet"]),
        (folder / "images.zip", seal["images"]),
        (path, seal["key"]),
    ):
        require(file_sha(f) == d, "Changed ballot or packet")
    ballot = read(folder / "ballot.json")
    require(
        ballot["packet_sha256"] == seal["packet"]
        and ballot["reviewer"]
        and ballot["familiarity"],
        "Ballot metadata",
    )
    key = read(path)
    votes = {}
    lookup = {r["id"]: r for r in rows}
    for card, v in zip(
        read(folder / "packet.json")["cards"], ballot["votes"], strict=True
    ):
        cid = card["id"]
        addr = key.pop(cid)
        r = lookup[addr["id"]]
        arms = groups(r)[card["answer_png"]]
        require(
            v["id"] == cid
            and arms == addr["arms"]
            and card["answer"] == r["arms"][arms[0]]["text"]
            and card["source_png"] == r["source"]
            and card["references"] == r["references"]
            and all(card[k] == r["fields"][k] for k in FIELDS),
            "Card or recipient mismatch",
        )
        flags = ("standalone", "specific", "unsupported", "uncertain")
        require(
            v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and v["reason"].strip()
            and all(isinstance(v[k], bool) for k in flags),
            "Invalid vote",
        )
        whole = v["fidelity"] == "whole"
        require(
            not whole
            or (
                card["answer"]
                and v["standalone"]
                and v["specific"]
                and not v["unsupported"]
            ),
            "Invalid whole vote",
        )
        for a in arms:
            output = r["arms"][a]
            votes[r["id"], a] = dict(
                **v,
                card=cid,
                id_original=r["id"],
                group=r["group"],
                split=r["split"],
                arm=a,
                reviewer=role,
                png=output["png"],
                stop=output["stop"],
                stopped_whole=whole and output["stop"] == "eos",
            )
    require(not key and len(votes) == len(rows) * len(ARMS), "Missing observations")
    return votes, ballot["familiarity"]


def summarize(rows, votes):
    counts = {}
    for a in ARMS:
        scores = [votes[r["id"], a] for r in rows]
        counts[a] = dict(
            n=len(scores),
            visible=Counter(v["fidelity"] for v in scores),
            stopped_whole=sum(v["stopped_whole"] for v in scores),
            stops=Counter(v["stop"] for v in scores),
            uncertain=sum(v["uncertain"] for v in scores),
            unsupported=sum(v["unsupported"] for v in scores),
        )
        for flag in (
            "base_verbatim",
            "fit_verbatim",
            "donor_verbatim",
            "reference_verbatim",
        ):
            hits = [votes[r["id"], a] for r in rows if r["arms"][a][flag]]
            counts[a][flag] = dict(
                n=len(hits), whole=sum(v["stopped_whole"] for v in hits)
            )
    paired = {}
    for a in ("bag", "exchanged", "plain", "base"):
        groups_order = sorted(rows, key=lambda r: r["group"])
        pairs = [
            (
                votes[r["id"], "ordered"]["stopped_whole"],
                votes[r["id"], a]["stopped_whole"],
            )
            for r in groups_order
        ]
        delta = np.array([int(x) - int(y) for x, y in pairs])
        bootstrap = (
            np.random.default_rng(20261209)
            .choice(delta, (10000, len(rows)), replace=True)
            .mean(axis=1)
        )
        info = dict(
            both=pairs.count((True, True)),
            gain=pairs.count((True, False)),
            loss=pairs.count((False, True)),
            neither=pairs.count((False, False)),
            difference=float(delta.mean()),
            interval=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        )
        for direction, expected in (
            ("first_gain", (True, False)),
            ("first_loss", (False, True)),
        ):
            info[direction] = next(
                (
                    r["id"]
                    for r in sorted(rows, key=lambda x: x["ordinal"])
                    if (
                        votes[r["id"], "ordered"]["stopped_whole"],
                        votes[r["id"], a]["stopped_whole"],
                    )
                    == expected
                ),
                None,
            )
        paired[a] = info
    return dict(
        arms=counts,
        paired=paired,
        passes=all(paired[a]["interval"][0] > 0 for a in ("bag", "exchanged", "plain")),
    )


def specimens(rows, votes):
    selected = {}
    for split in SPLITS:
        cases = sorted(
            (r for r in rows if r["split"] == split), key=lambda r: r["ordinal"]
        )
        examples = {}

        def pack(row, arms):
            if row is None:
                return None
            result = {
                k: row[k]
                for k in (
                    "id",
                    "split",
                    "ordinal",
                    "group",
                    "fields",
                    "source",
                    "references",
                    "donor_id",
                    "donor_gloss",
                )
            }
            result["arms"] = {
                a: dict(output=row["arms"][a], vote=votes[row["id"], a]) for a in arms
            }
            return result

        for label in ("whole", "partial", "failure"):

            def eligible(r):
                v = votes[r["id"], "ordered"]
                if label == "failure":
                    return not v["stopped_whole"]
                return (
                    v["stopped_whole"]
                    if label == "whole"
                    else v["fidelity"] == "partial"
                )

            examples["first_ordered_" + label] = pack(
                next((r for r in cases if eligible(r)), None), ["ordered"]
            )
        for a in ("bag", "exchanged", "plain", "base"):
            for direction, x, y in (("gain", True, False), ("loss", False, True)):
                row = next(
                    (
                        r
                        for r in cases
                        if votes[r["id"], "ordered"]["stopped_whole"] == x
                        and votes[r["id"], a]["stopped_whole"] == y
                    ),
                    None,
                )
                examples["first_" + direction + "_vs_" + a] = pack(row, ("ordered", a))
        selected[split] = examples
    return selected


def join(primary, secondary):
    require(primary != secondary, "Repeated ballot")
    bind = read(OUT / "packet_seal.json")
    rowpath = PRIVATE / "keys/rows.jsonl.gz"
    require(file_sha(rowpath) == bind["rows"], "Source grades changed")
    rows = read_rows(rowpath)
    reviewers, votes = {}, {}
    for role, pin in zip(ROLES, (primary, secondary), strict=True):
        votes[role], familiarity = resolve(role, pin, bind["reviewers"][role], rows)
        folds = {
            s: summarize([r for r in rows if r["split"] == s], votes[role])
            for s in SPLITS
        }
        reviewers[role] = dict(
            ballot=pin,
            familiarity=familiarity,
            splits=folds,
            passes=all(v["passes"] for v in folds.values()),
        )
    save(
        OUT / "specimens.json",
        encode({role: specimens(rows, votes[role]) for role in ROLES}),
    )
    save(OUT / "scores.jsonl.gz", rowpath.read_bytes())
    for role in ROLES:
        save(OUT / role / "ballot.json", (PRIVATE / role / "ballot.json").read_bytes())
        for name in ("packet.json", "images.zip"):
            save(OUT / role / name, (PRIVATE / role / name).read_bytes())
        save(
            OUT / role / "mapping.json",
            (PRIVATE / "keys" / (role + ".json")).read_bytes(),
        )
    entries = [
        dict(v, card=v["id"], id=v["id_original"])
        for table in votes.values()
        for v in table.values()
    ]
    save(OUT / "judgments.jsonl.gz", zipped_rows(entries))
    agreed = {
        s: agreement(
            [
                tuple(votes[role][r["id"], arms[0]]["fidelity"] for role in ROLES)
                for r in rows
                if r["split"] == s
                for arms in groups(r).values()
            ]
        )
        for s in SPLITS
    }
    result = dict(
        reviewers=reviewers,
        passes=reviewers["primary"]["passes"],
        agreement=agreed,
        native=bind["native"],
        files={
            str(p.relative_to(OUT)): file_sha(p)
            for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.name not in ("result.json", "recount.json")
        },
    )
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"), result["passes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    for step, fields in (("mask", ("native", "reservation")), ("join", ROLES)):
        subparser = sub.add_parser(step)
        for f in fields:
            subparser.add_argument(f)
    args = parser.parse_args()
    if args.step == "mask":
        mask(args.native, args.reservation)
    else:
        join(args.primary, args.secondary)
