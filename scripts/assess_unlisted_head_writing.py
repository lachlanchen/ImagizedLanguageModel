"""Authenticate both unlisted-head releases before preparing private masked definition readings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import secrets
from zipfile import ZipFile

import numpy as np

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.compare_qwen_pictured_translation import render
from scripts.etym import unlisted_head_references as data
from scripts.reserve_visual_derivative_assessment import (
    OUT as PRIMARY,
    SPLITS,
    file_sha,
    read_rows,
    sha,
)
from scripts.review_tla_translation import canon, zip_bytes
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.score_visual_derivative import natural, zipped_rows
from scripts.verify_unlisted_head_selection import OUT
from scripts.verify_unlisted_head_requests import PAGES, QWEN

ARMS = ("masked", "edit", "base", "attested", "head", "page")
ROLES = ("primary", "secondary")
SECRET = Path("artifacts/masked_headword_dictionary")
PLAN_SHA = "a5e1079377156b053b7466b6478c2ad71c48f1b4fd3eaf101a766e03a9446d50"
REQUEST_CHECK = "d07dd0b1cce821c52de08e5d8a3ad898d7fdf9ccee4542e76d239ce633808652"
RUBRIC = (
    "Each request is an English headword pictured alone. Judge its reply using every supplied "
    "authenticated English dictionary sense. Whole requires an intelligible standalone dictionary "
    "definition that expresses a complete defensible sense, including essential roles, category, "
    "relation, restriction and polarity. Gloss fragments may be complete. A plausible topic, "
    "a circular definition, material unsupported assertion, or an incomplete relation cannot earn whole. "
    "Partial requires a substantive supported part. Give none for an incorrect or blank answer, "
    "ungradable when genuinely indeterminate. Preserve observed wording. Write one vote per card in "
    "packet order: id, fidelity (whole/partial/none/ungradable), standalone, specific, unsupported, "
    "uncertain (booleans), and reason (case-specific). Whole requires standalone and specific to be "
    "true and unsupported false. Ballot fields: reviewer, familiarity, packet_sha256, votes. "
    "Keep all words, alternatives, replies and judgments private through both seals."
)


def release_rows(native, qwen, primary_ballot, secondary_ballot):
    require(primary_ballot != secondary_ballot, "Two original primary ballots required")
    parent = read(PRIMARY / "result.json")
    for role, pin in zip(ROLES, (primary_ballot, secondary_ballot)):
        require(
            parent["reviewers"][role]["ballot"] == pin
            and file_sha(PRIMARY / "reading" / role / "ballot.json") == pin,
            "Original four-field assessment still pending or changed",
        )
    require(
        file_sha(OUT / "requests.json") == REQUEST_CHECK
        and file_sha(QWEN / "requests.json") == PLAN_SHA,
        "Different verified request plan",
    )
    eligibility = data.authenticate(native, qwen)
    for split in SPLITS:
        enrolled = [r for r in eligibility["cases"] if r["split"] == split]
        verified_groups = {r["group"] for r in enrolled if r["available"]}
        require(
            len(enrolled) == 24
            and len(verified_groups) == eligibility["counts"][split]["verified"]
            and len(verified_groups) >= 16,
            "External coverage threshold failed",
        )
    sources = [r for split in SPLITS for r in data.src.inputs(split)]
    pages = read_rows(PAGES / "pages.jsonl.gz")
    native_rows = read_rows(data.NATIVE / "emissions.jsonl.gz")
    qrows = read(QWEN / "responses.json")["cases"]
    requests = read(QWEN / "requests.json")["cases"]
    rows = []
    images = {}
    with ZipFile(data.NATIVE / "pixels.zip") as small, ZipFile(
        QWEN / "pixels.zip"
    ) as large, ZipFile(QWEN / "raw.zip") as raw, ZipFile(
        QWEN / "requests.zip"
    ) as wire, ZipFile(PAGES / "pixels.zip") as pp:
        for src, p, n, q, req, avail in zip(
            sources,
            pages,
            native_rows,
            qrows,
            requests,
            eligibility["cases"],
            strict=True,
        ):
            sid = src["id"]
            require(
                all(x["id"] == sid for x in (p, n, q, req, avail))
                and n["attested_page_png"] == p["attested_page_png"],
                "Case/image substitution",
            )
            stored = {}
            for arm in ARMS[:4]:
                v = n["arms"][arm]
                text = v["text"]
                blob = small.read(v["png"] + ".png")
                require(
                    ink.read_answer(blob) == text and ink.answer(text) == blob,
                    "Unreadable native answer",
                )
                if p["page_png"] is None and arm != "attested":
                    require(
                        not text and not natural(v["stop"]),
                        "Expected abstention without a page",
                    )
                if arm == "base" and p["page_png"]:
                    require(
                        ink.read_source(pp.read(p["page_png"] + ".png"))["base_gloss"]
                        == text,
                        "Wrong recovered base wording",
                    )
                stored[arm] = {k: v[k] for k in ("text", "png", "stop")}
            for arm in ("head", "page"):
                v = q["arms"][arm]
                route = req["arms"][arm]
                body = raw.read(v["request_member"])
                require(
                    body == wire.read(route["request_member"])
                    and sha(body) == route["request_sha256"],
                    "Wrong submitted request",
                )
                txt = raw.read(v["utf8_member"]).decode()
                require(txt == v["text"], "Detached Qwen UTF-8")
                http = raw.read(v["http_member"])
                require(sha(http) == v["http_sha256"], "Wrong HTTP response")
                if v["stop"] != "failed":
                    received = json.loads(http)
                    require(
                        received["message"]["content"] == txt
                        and {"stop": "eos", "length": "cap"}.get(
                            received["done_reason"]
                        )
                        == v["stop"],
                        "Wrong Qwen content or stop",
                    )
                shown = large.read(v["png"] + ".png")
                try:
                    expected = ink.answer(txt)
                except ValueError:
                    expected = render(txt)
                require(shown == expected, "Wrong Qwen answer surface")
                stored[arm] = {k: v[k] for k in ("text", "png", "stop")}
            if p["page_png"] is None:
                require(
                    stored["head"] == stored["page"],
                    "Fallback changed head-only response",
                )
            images[src["source"]] = src["png"]
            rows.append(
                dict(
                    split=src["split"],
                    ordinal=src["ordinal"],
                    id=sid,
                    group=src["group"],
                    head=ink.read_answer(src["png"]),
                    head_png=src["source"],
                    page_png=p["page_png"],
                    attested_page_png=p["attested_page_png"],
                    available=avail["available"],
                    arms=stored,
                )
            )
    # No private dictionary store is accessed until every logical response has passed the wire/pixel checks.
    refs = {r["id"]: r for s in SPLITS for r in data.references(s, native, qwen)}
    require(len(rows) == len(refs) == 48, "Incomplete cohort")
    for r in rows:
        v = refs[r["id"]]
        require(
            bool(v["definitions"]) == r["available"]
            and len(v["addresses"]) == len(v["definitions"]),
            "Wrong definition eligibility",
        )
        r.update(definitions=v["definitions"], addresses=v["addresses"])
    return rows, images


def groups(row):
    result = defaultdict(list)
    for arm in ARMS:
        result[canon(row["arms"][arm]["text"])].append(arm)
    return result


def mask(native, qwen, primary, secondary):
    rows, images = release_rows(native, qwen, primary, secondary)
    save(SECRET / "keys/rows.jsonl.gz", zipped_rows(rows))
    seals = {}
    for role in ROLES:
        seedfile = SECRET / "keys" / (role + ".seed")
        if not seedfile.exists():
            save(seedfile, secrets.token_bytes(32))
            seedfile.chmod(0o600)
        seed = seedfile.read_bytes()
        cards, key, pixels = [], {}, {}
        for r in rows:
            if not r["available"]:
                continue
            pixels[r["head_png"] + ".png"] = images[r["head_png"]]
            for text, methods in groups(r).items():
                cid = h(seed, r["id"], text)
                require(cid not in key, "Opaque ID collision")
                key[cid] = dict(id=r["id"], arms=methods)
                display = render(text)
                pixels[sha(display) + ".png"] = display
                cards.append(
                    dict(
                        id=cid,
                        head=r["head"],
                        source_png=r["head_png"],
                        references=r["definitions"],
                        answer=text,
                        answer_png=sha(display),
                    )
                )
        folder = SECRET / role
        save(folder / "images.zip", zip_bytes(pixels))
        save(
            folder / "packet.json",
            encode(
                dict(
                    cards=sorted(cards, key=lambda c: c["id"]),
                    rubric=RUBRIC,
                    credit="Dictionary senses by English Wiktionary contributors via Kaikki/Wiktextract, CC BY-SA 4.0 and GFDL.",
                    images_sha256=file_sha(folder / "images.zip"),
                )
            ),
        )
        save(SECRET / "keys" / (role + ".json"), encode(key))
        seals[role] = dict(
            cards=len(cards),
            packet=file_sha(folder / "packet.json"),
            images=file_sha(folder / "images.zip"),
            key=file_sha(SECRET / "keys" / (role + ".json")),
        )
    receipt = dict(
        native=native,
        qwen=qwen,
        availability=data.AVAILABILITY_SHA256,
        prior_ballots=[primary, secondary],
        rows_sha256=file_sha(SECRET / "keys/rows.jsonl.gz"),
        reviewers=seals,
    )
    save(OUT / "packet_seal.json", encode(receipt))
    print(json.dumps(seals))


def resolve(rows, role, pin, seal):
    folder = SECRET / role
    require(
        file_sha(folder / "ballot.json") == pin
        and file_sha(folder / "packet.json") == seal["packet"]
        and file_sha(folder / "images.zip") == seal["images"]
        and file_sha(SECRET / "keys" / (role + ".json")) == seal["key"],
        "Wrong ballot or packet seal",
    )
    packet, ballot, key = (
        read(folder / "packet.json"),
        read(folder / "ballot.json"),
        read(SECRET / "keys" / (role + ".json")),
    )
    require(
        ballot["reviewer"]
        and ballot["familiarity"]
        and ballot["packet_sha256"] == seal["packet"],
        "Unbound reviewer",
    )
    lookup = {
        (r["head_png"], text): (r, arms)
        for r in rows
        if r["available"]
        for text, arms in groups(r).items()
    }
    votes = {}
    for c, v in zip(packet["cards"], ballot["votes"], strict=True):
        r, arms = lookup.pop((c["source_png"], c["answer"]))
        require(
            v["id"] == c["id"]
            and c["head"] == r["head"]
            and c["references"] == r["definitions"]
            and key.pop(c["id"]) == dict(id=r["id"], arms=arms),
            "Wrong card",
        )
        flags = ("uncertain", "unsupported", "standalone", "specific")
        require(
            v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and v["reason"].strip()
            and all(isinstance(v[k], bool) for k in flags),
            "Invalid vote",
        )
        if v["fidelity"] == "whole":
            require(
                c["answer"]
                and v["standalone"]
                and v["specific"]
                and not v["unsupported"],
                "Inconsistent whole vote",
            )
        for arm in arms:
            o = r["arms"][arm]
            votes[r["id"], arm] = dict(
                split=r["split"],
                id=r["id"],
                group=r["group"],
                arm=arm,
                reviewer=role,
                card=c["id"],
                png=o["png"],
                stop=o["stop"],
                fidelity=v["fidelity"],
                **{k: v[k] for k in flags},
                stopped_whole=bool(
                    c["answer"] and natural(o["stop"]) and v["fidelity"] == "whole"
                ),
            )
    require(not lookup and not key, "Incomplete grade restoration")
    return votes, ballot["familiarity"]


def summarize(rows, votes, split):
    available = [r for r in rows if r["available"]]
    counts = {}
    for a in ARMS:
        grades = [votes[r["id"], a] for r in available]
        by_state = {}
        for state, selected in (
            ("recovered", [r for r in available if r["page_png"]]),
            ("absent", [r for r in available if not r["page_png"]]),
            (
                "exact_input",
                [r for r in available if r["page_png"] == r["attested_page_png"]],
            ),
            (
                "different_input",
                [
                    r
                    for r in available
                    if r["page_png"] and r["page_png"] != r["attested_page_png"]
                ],
            ),
        ):
            by_state[state] = dict(
                n=len(selected),
                stopped_whole=sum(votes[r["id"], a]["stopped_whole"] for r in selected),
            )
        counts[a] = dict(
            stopped_whole=sum(v["stopped_whole"] for v in grades),
            visible=Counter(v["fidelity"] for v in grades),
            uncertainty=sum(v["uncertain"] for v in grades),
            unsupported=sum(v["unsupported"] for v in grades),
            stops_all=Counter(r["arms"][a]["stop"] for r in rows),
            by_page=by_state,
        )
    comparisons = {}
    for a in ARMS[1:]:
        categories = Counter()
        first = {}
        delta = {}
        for r in available:
            x, y = (
                votes[r["id"], "masked"]["stopped_whole"],
                votes[r["id"], a]["stopped_whole"],
            )
            tag = ("both" if y else "gain") if x else ("loss" if y else "neither")
            categories[tag] += 1
            if tag in ("gain", "loss"):
                first.setdefault(tag, r["id"])
            delta[r["group"]] = int(x) - int(y)
        require(len(delta) == len(available), "Repeated evaluation family")
        d = np.array([delta[g] for g in sorted(delta)])
        boot = (
            np.random.default_rng(20261210 + (split == "test"))
            .choice(d, (10000, len(d)))
            .mean(1)
        )
        comparisons[a] = dict(
            counts={k: categories[k] for k in ("both", "gain", "loss", "neither")},
            delta=float(d.mean()),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            first={k: first.get(k) for k in ("gain", "loss")},
        )
    return dict(
        enrolled=len(rows),
        scorable=len(available),
        missing=len(rows) - len(available),
        arms=counts,
        paired=comparisons,
        passes=all(comparisons[a]["interval"][0] > 0 for a in ("edit", "base")),
    )


def join(primary, secondary):
    seal = read(OUT / "packet_seal.json")
    require(
        primary != secondary
        and file_sha(SECRET / "keys/rows.jsonl.gz") == seal["rows_sha256"],
        "Changed originals or repeated ballot",
    )
    rows = read_rows(SECRET / "keys/rows.jsonl.gz")
    result = dict(reviewers={}, agreement={})
    joined = []
    by_role = {}
    for role, pin in zip(ROLES, (primary, secondary)):
        grades, familiarity = resolve(rows, role, pin, seal["reviewers"][role])
        joined.extend(grades.values())
        by_role[role] = grades
        results = {
            s: summarize([r for r in rows if r["split"] == s], grades, s)
            for s in SPLITS
        }
        result["reviewers"][role] = dict(
            splits=results,
            passes=all(t["passes"] for t in results.values()),
            ballot_sha256=pin,
            familiarity=familiarity,
        )
    for s in SPLITS:
        pairs = [
            tuple(by_role[role][r["id"], arms[0]]["fidelity"] for role in ROLES)
            for r in rows
            if r["available"] and r["split"] == s
            for arms in groups(r).values()
        ]
        result["agreement"][s] = agreement(pairs)
    save(OUT / "judgments.jsonl.gz", zipped_rows(joined))
    result.update(
        passes=result["reviewers"]["primary"]["passes"],
        judgments_sha256=file_sha(OUT / "judgments.jsonl.gz"),
        packets_sha256=file_sha(OUT / "packet_seal.json"),
    )
    save(OUT / "result.json", encode(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    m = sub.add_parser("mask")
    for key in ("native", "qwen", "original_primary", "original_secondary"):
        m.add_argument(key)
    j = sub.add_parser("join")
    j.add_argument("primary")
    j.add_argument("secondary")
    a = p.parse_args()
    if a.step == "mask":
        mask(a.native, a.qwen, a.original_primary, a.original_secondary)
    else:
        join(a.primary, a.secondary)
