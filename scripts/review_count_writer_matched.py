"""Prepare and score matched 3-way rereads only after each original study closes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import secrets

import numpy as np
from scripts.assess_unlisted_head_writing import (
    SECRET as ORIGINAL_HEAD_PRIVATE,
    RUBRIC as HEAD_RUBRIC,
)
from scripts.assess_visual_usage import encode, read, require, save
from scripts.compare_qwen_pictured_translation import render
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    file_sha,
    read_rows,
    sha,
)
from scripts.review_tla_translation import canon, zip_bytes
from scripts.review_visual_derivative import ROLES, RUBRIC
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_visual_derivative import natural, verified_archive, zipped_rows
from scripts.verify_full_count_match import EVID, FULL, OUT, TASKS, verify_full

ARMS = ("count", "masked", "qwen")
PRIVATE = Path("artifacts/matched_count_definition_panels")


def original(task, native, qwen, result_pin, primary, secondary):
    four = task == "four_field"
    name = "visual_derivative_assessment" if four else "unlisted_head_assessment"
    root = EVID / name
    require(
        primary != secondary and file_sha(root / "result.json") == result_pin,
        "Original paired assessment still pending or changed",
    )
    result = read(root / "result.json")
    for role, pin in zip(ROLES, (primary, secondary), strict=True):
        path = (
            root / "reading" / role / "ballot.json"
            if four
            else ORIGINAL_HEAD_PRIVATE / role / "ballot.json"
        )
        field = "ballot" if four else "ballot_sha256"
        require(
            result["reviewers"][role][field] == pin and file_sha(path) == pin,
            "Original ballot has not sealed",
        )
    if four:
        from scripts.etym import affix_definition_data as data

        receipt = root / "numeric.json"
        require(
            file_sha(receipt) == result["numeric"], "Original numeric release changed"
        )
        meta = read(receipt)
        rows = root / "scores.jsonl.gz"
        row_pin = meta["ledger_sha256"]
    else:
        from scripts.etym import unlisted_head_references as data

        receipt = root / "packet_seal.json"
        require(
            file_sha(receipt) == result["packets_sha256"],
            "Original packet binding changed",
        )
        meta = read(receipt)
        rows = ORIGINAL_HEAD_PRIVATE / "keys/rows.jsonl.gz"
        row_pin = meta["rows_sha256"]
    require(
        (meta["native"], meta["qwen"]) == (native, qwen),
        "Wrong original native or Qwen output seal",
    )
    data.authenticate(native, qwen)
    require(file_sha(rows) == row_pin, "Original case-to-reference join changed")
    return {r["id"]: r for r in read_rows(rows) if not four or "qwen" in r["arms"]}


def mask(task, full, native, qwen, previous, first, second):
    # The full source-only check can also execute before original review closures.
    verify_full(full)
    prior = original(task, native, qwen, previous, first, second)
    preds = read_rows(FULL / (task + ".emissions.jsonl.gz"))
    images = verified_archive(FULL / (task + ".pixels.zip"))
    rows = []
    four = task == "four_field"
    for p in preds:
        row = prior.pop(p["id"])
        require(
            all(row[k] == p[k] for k in ("split", "group", "ordinal"))
            and row["source" if four else "head_png"] == p["source"],
            "Wrong original source",
        )
        public_fields = row["fields"] if four else {"head": row["head"]}
        references = row["references" if four else "definitions"]
        arms = {
            "count": p["arms"]["count"],
            "masked": row["arms"]["masked"],
            "qwen": row["arms"]["qwen" if four else "page"],
        }
        if p["input_page"] is None:
            require(
                not arms["count"]["text"]
                and not arms["masked"]["text"]
                and not four
                and arms["qwen"] == row["arms"]["head"],
                "Wrong matched head fallback",
            )
        rows.append(
            dict(
                id=p["id"],
                split=p["split"],
                group=p["group"],
                ordinal=p["ordinal"],
                source=p["source"],
                input_page=p["input_page"],
                seconds=p["seconds"],
                fields=public_fields,
                references=references,
                arms={
                    a: {k: v[k] for k in ("png", "text", "stop")}
                    for a, v in arms.items()
                },
            )
        )
    require(not prior, "Unpaired original request")
    folder = PRIVATE / task
    save(folder / "keys/rows.jsonl.gz", zipped_rows(rows))
    reviewers = {}
    for role in ROLES:
        seedpath = folder / "keys" / (role + ".seed")
        if not seedpath.exists():
            save(seedpath, secrets.token_bytes(32))
            seedpath.chmod(0o600)
        seed = seedpath.read_bytes()
        cards = []
        mapping = {}
        pixels = {}
        for r in rows:
            if not r["references"]:
                continue
            pixels[r["source"] + ".png"] = images[r["source"]]
            arms = defaultdict(list)
            for a, v in r["arms"].items():
                arms[canon(v["text"])].append(a)
            for t, names in arms.items():
                cid = h(seed, r["id"], t)
                blob = render(t)
                digest = sha(blob)
                pixels[digest + ".png"] = blob
                cards.append(
                    dict(
                        id=cid,
                        **r["fields"],
                        source_png=r["source"],
                        answer=t,
                        answer_png=digest,
                        references=r["references"],
                    )
                )
                mapping[cid] = dict(id=r["id"], arms=names)
        require(len(cards) == len(mapping), "Duplicate mask identifiers")
        where = folder / role
        save(where / "images.zip", zip_bytes(pixels))
        save(
            where / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda c: c["id"]),
                    rubric=RUBRIC if four else HEAD_RUBRIC,
                    images_sha256=file_sha(where / "images.zip"),
                    credit="Princeton WordNet"
                    if four
                    else "English Wiktionary contributors via Kaikki",
                )
            ),
        )
        save(folder / "keys" / (role + ".json"), encode(mapping))
        reviewers[role] = dict(
            packet=file_sha(where / "packet.json"),
            images=file_sha(where / "images.zip"),
            key=file_sha(folder / "keys" / (role + ".json")),
            cards=len(cards),
        )
    save(
        OUT / task / "packet_seal.json",
        encode(
            dict(
                full=full,
                original_native=native,
                original_qwen=qwen,
                original_assessment=previous,
                original_ballots=[first, second],
                reviewers=reviewers,
                rows=file_sha(folder / "keys/rows.jsonl.gz"),
            )
        ),
    )
    print(reviewers)


def paired(rows, scores, comparator, seed):
    ordered = sorted(rows, key=lambda r: r["group"].encode())
    require(len(ordered) == len({r["group"] for r in ordered}), "Repeated family")
    pairs = [
        (
            scores[r["id"], "count"]["stopped_whole"],
            scores[r["id"], comparator]["stopped_whole"],
        )
        for r in ordered
    ]
    delta = np.array([int(x) - int(y) for x, y in pairs])
    boot = np.random.default_rng(seed).choice(delta, (10000, len(delta))).mean(1)
    out = dict(
        both=pairs.count((True, True)),
        gain=pairs.count((True, False)),
        loss=pairs.count((False, True)),
        neither=pairs.count((False, False)),
        mean=float(delta.mean()),
        interval=np.percentile(boot, [2.5, 97.5]).tolist(),
    )
    for name, x, y in (("first_gain", True, False), ("first_loss", False, True)):
        row = next(
            (
                r
                for r in sorted(rows, key=lambda r: r["ordinal"])
                if scores[r["id"], "count"]["stopped_whole"] == x
                and scores[r["id"], comparator]["stopped_whole"] == y
            ),
            None,
        )
        out[name] = row["id"] if row else None
    return out


def join(task, primary, secondary):
    folder = PRIVATE / task
    dest = OUT / task
    seal = read(dest / "packet_seal.json")
    require(
        primary != secondary
        and file_sha(folder / "keys/rows.jsonl.gz") == seal["rows"],
        "Changed rows or repeated ballot",
    )
    rows = read_rows(folder / "keys/rows.jsonl.gz")
    lookup = {r["id"]: r for r in rows}
    counts = {}
    judgments = []
    unique = {}
    for role, pin in zip(ROLES, (primary, secondary), strict=True):
        where = folder / role
        rseal = seal["reviewers"][role]
        keyfile = folder / "keys" / (role + ".json")
        for f, d in (
            (where / "ballot.json", pin),
            (keyfile, rseal["key"]),
            (where / "packet.json", rseal["packet"]),
            (where / "images.zip", rseal["images"]),
        ):
            require(file_sha(f) == d, "Changed ballot materials")
        packet = read(where / "packet.json")
        ballot = read(where / "ballot.json")
        mapping = read(keyfile)
        require(
            ballot["packet_sha256"] == rseal["packet"]
            and ballot["familiarity"]
            and ballot["reviewer"],
            "Unbound ballot",
        )
        scores = {}
        unique[role] = {}
        for c, v in zip(packet["cards"], ballot["votes"], strict=True):
            m = mapping.pop(c["id"])
            r = lookup[m["id"]]
            require(
                c["id"] == v["id"]
                and c["source_png"] == r["source"]
                and c["references"] == r["references"]
                and all(c[k] == val for k, val in r["fields"].items()),
                "Wrong original card",
            )
            valid = [a for a in ARMS if canon(r["arms"][a]["text"]) == c["answer"]]
            require(
                set(valid) == set(m["arms"])
                and v["fidelity"] in ("whole", "partial", "none", "ungradable")
                and v["reason"].strip()
                and all(
                    isinstance(v[k], bool)
                    for k in ("uncertain", "unsupported", "specific", "standalone")
                ),
                "Invalid vote or mask",
            )
            whole = v["fidelity"] == "whole"
            require(
                not whole
                or (
                    c["answer"]
                    and v["specific"]
                    and v["standalone"]
                    and not v["unsupported"]
                ),
                "Inconsistent whole",
            )
            unique[role][r["split"], r["id"], c["answer"]] = v["fidelity"]
            for a in valid:
                o = r["arms"][a]
                scores[r["id"], a] = dict(
                    v,
                    card=v["id"],
                    id=r["id"],
                    arm=a,
                    group=r["group"],
                    split=r["split"],
                    reviewer=role,
                    stop=o["stop"],
                    png=o["png"],
                    stopped_whole=whole and natural(o["stop"]),
                )
        require(
            not mapping
            and len(scores) == len(ARMS) * sum(bool(r["references"]) for r in rows),
            "Incomplete restoration",
        )
        folds = {}
        for split in SPLITS:
            all_cases = [r for r in rows if r["split"] == split]
            sub = [r for r in all_cases if r["references"]]
            folds[split] = dict(
                enrolled=len(all_cases),
                verified=len(sub),
                missing=len(all_cases) - len(sub),
                arms={},
                paired={},
            )
            for a in ARMS:
                vals = [scores[r["id"], a] for r in sub]
                folds[split]["arms"][a] = dict(
                    stopped_whole=sum(v["stopped_whole"] for v in vals),
                    visible=Counter(v["fidelity"] for v in vals),
                    uncertain=sum(v["uncertain"] for v in vals),
                    stops_all=Counter(r["arms"][a]["stop"] for r in all_cases),
                    by_page={
                        str(page): dict(
                            enrolled=sum(
                                bool(r["input_page"]) == page for r in all_cases
                            ),
                            verified=sum(bool(r["input_page"]) == page for r in sub),
                            whole=sum(
                                scores[r["id"], a]["stopped_whole"]
                                for r in sub
                                if bool(r["input_page"]) == page
                            ),
                        )
                        for page in (True, False)
                    },
                )
                if a != "count":
                    folds[split]["paired"][a] = paired(
                        sub, scores, a, 20261216 if split == "dev" else 20261217
                    )
        counts[role] = dict(splits=folds, familiarity=ballot["familiarity"], ballot=pin)
        judgments.extend(scores.values())
        if task == "four_field":
            for f in ("ballot.json", "packet.json", "images.zip"):
                save(dest / role / f, (where / f).read_bytes())
        save(dest / role / "mapping.json", keyfile.read_bytes())
    if task == "unlisted":
        # The individually acquired senses and explanations quoting them stay
        # in the authenticated private packets. Preserve the public vote linkage.
        judgments = [
            {k: val for k, val in v.items() if k != "reason"}
            | {"reason_sha256": sha(v["reason"].encode())}
            for v in judgments
        ]
        rows = [
            {k: val for k, val in r.items() if k != "references"}
            | {"reference_sha256": [sha(t.encode()) for t in r["references"]]}
            for r in rows
        ]
    save(dest / "judgments.jsonl.gz", zipped_rows(judgments))
    save(dest / "cases.jsonl.gz", zipped_rows(rows))
    require(
        unique["primary"].keys() == unique["secondary"].keys(),
        "Different masked responses between readers",
    )
    agree = {
        s: agreement(
            [
                tuple(unique[role][key] for role in ROLES)
                for key in unique["primary"]
                if key[0] == s
            ]
        )
        for s in SPLITS
    }
    save(
        dest / "result.json",
        encode(
            dict(
                reviewers=counts,
                agreement=agree,
                cost_sha256=file_sha(FULL / "cost.json"),
                files={
                    str(p.relative_to(dest)): file_sha(p)
                    for p in sorted(dest.rglob("*"))
                    if p.is_file() and p.name != "result.json"
                },
            )
        ),
    )
    print(file_sha(dest / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="step", required=True)
    m = s.add_parser("mask")
    m.add_argument("task", choices=TASKS)
    for f in ("full", "native", "qwen", "previous", "first", "second"):
        m.add_argument(f)
    j = s.add_parser("join")
    j.add_argument("task", choices=TASKS)
    j.add_argument("primary")
    j.add_argument("secondary")
    args = vars(p.parse_args())
    step = args.pop("step")
    (mask if step == "mask" else join)(**args)
