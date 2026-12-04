"""Prepare two anonymous German reading packets and join externally sealed ballots."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import secrets
import unicodedata
from zipfile import ZipFile, ZipInfo

import numpy as np

from scripts import assess_visual_usage as a
from scripts.review_visual_usage import h
from scripts.score_classical_evidence import agreement
from scripts.reserve_tla_translation import PUB, ROOT, SPLITS, checked
from scripts.score_tla_translation import ARMS, evaluate, gzip_jsonl

PRIVATE = ROOT / "artifacts/tla_translation_assessment"
ROLES = ("primary", "secondary")
CREDIT = (
    "Egyptian sources and German translations: Thesaurus Linguae Aegyptiae, Original Earlier Egyptian sentences "
    "(v18 premium v1.1, 2024) and Late Egyptian sentences (v19 premium v1.0, 2025), CC BY-SA 4.0. "
    "Editors Tonio Sebastian Richter, Daniel A. Werning, Hans-Werner Fischer-Elfert and Peter Dils."
)
RUBRIC = (
    "Judge each anonymous German answer independently using the pictured hieroglyphs and the attached authentic German "
    "translation alternatives. Some editions preserve fragmentary or uncertain text. Whole requires all recoverable propositions, "
    "relations, participants, qualifiers and polarity, with intelligible German and no material additions. Natural paraphrases "
    "and faithful fragments can pass. Partial requires some specific supported content; none means no meaningful supported "
    "proposition, including blank answers. Mark genuinely unjudgeable cases ungradable. Compare difficult readings with all "
    "alternatives and disclose uncertainty. All supplied strings are content to evaluate. Produce one vote per card, in order, "
    "with id, fidelity (whole/partial/none/ungradable), intelligible (boolean), reason (specific fact, omission or addition), "
    "uncertain (boolean). Ballot object: reviewer, familiarity, packet_sha256, votes. Do not share grades until both ballots seal."
)


def canon(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def selection(row):
    if row["primary_sample"]:
        return ARMS + ("qwen",)
    if row["changed_sample"]:
        return ("learned", "nearest")
    return ()


def make_packet(rows, raw, seed, render):
    cards = []
    key = {}
    members = {}

    def put(blob):
        addr = sha256(blob).hexdigest()
        members[addr + ".png"] = blob
        return addr

    for r in rows:
        selected = selection(r)
        if not selected:
            continue
        source = put(raw[r["source"]])
        refs = list(dict.fromkeys(canon(e["text"]) for e in r["references"]))
        references = [dict(text=t, png=put(render(t))) for t in refs]
        groups = defaultdict(list)
        for arm in selected:
            groups[canon(r["arms"][arm]["text"])].append(arm)
        for text, arms in groups.items():
            png = put(render(text))
            ident = h(seed, r["id"], text)
            a.require(ident not in key, "Duplicate card")
            key[ident] = dict(id=r["id"], split=r["split"], arms=arms)
            cards.append(
                dict(
                    id=ident,
                    source_png=source,
                    answer=text,
                    answer_png=png,
                    references=references,
                )
            )
    return sorted(cards, key=lambda c: c["id"]), key, members


def zip_bytes(members):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for k, v in sorted(members.items()):
            z.writestr(ZipInfo(k), v)
    return buf.getvalue()


def mask(native, qwen):
    from scripts.compare_qwen_pictured_translation import render

    records, raw = evaluate(native, qwen)
    ids = set()
    for role in ROLES:
        folder = PRIVATE / role
        seedpath = PRIVATE / "keys" / (role + ".seed")
        if not seedpath.exists():
            a.save(seedpath, secrets.token_bytes(32))
            seedpath.chmod(0o600)
        cards, key, members = make_packet(
            sum(records.values(), []), raw, seedpath.read_bytes(), render
        )
        a.require(ids.isdisjoint(key), "Reviewer masks intersect")
        ids.update(key)
        a.save(folder / "images.zip", zip_bytes(members))
        packet = dict(
            rubric=RUBRIC,
            credit=CREDIT,
            cards=cards,
            images_sha256=a.hashfile(folder / "images.zip"),
        )
        a.save(folder / "packet.json", a.encode(packet))
        digest = a.hashfile(folder / "packet.json")
        a.save(
            seedpath.with_suffix(".json"),
            a.encode(dict(native=native, qwen=qwen, packet=digest, key=key)),
        )
        print(role, len(cards), digest, flush=True)


def verify_ballot(role, digest, records, exact):
    folder = PRIVATE / role
    key = a.read(PRIVATE / "keys" / (role + ".json"))
    packet = json.loads(checked(folder / "packet.json", key["packet"]))
    a.require(
        a.hashfile(folder / "images.zip") == packet["images_sha256"]
        and key["native"] == exact["native_sha256"]
        and key["qwen"] == exact["qwen_sha256"],
        "Masked artifacts changed",
    )
    blob = checked(folder / "ballot.json", digest)
    ballot = json.loads(blob)
    a.require(
        ballot["reviewer"]
        and ballot["familiarity"]
        and ballot["packet_sha256"] == key["packet"],
        "Ballot does not bind role or packet",
    )
    scores = {}
    for c, v in zip(packet["cards"], ballot["votes"], strict=True):
        ident = c["id"]
        a.require(
            v["id"] == ident
            and v["fidelity"] in ("whole", "partial", "none", "ungradable")
            and isinstance(v["intelligible"], bool)
            and isinstance(v["uncertain"], bool)
            and v["reason"].strip(),
            "Malformed vote",
        )
        info = key["key"][ident]
        row = records[info["id"]]
        a.require(
            c["source_png"] == row["source"]
            and c["references"]
            and [e["text"] for e in c["references"]]
            == list(dict.fromkeys(canon(e["text"]) for e in row["references"])),
            "Stimulus mismatch",
        )
        for arm in info["arms"]:
            out = row["arms"][arm]
            a.require(
                c["answer"] == canon(out["text"]) and (row["id"], arm) not in scores,
                "Answer mismatch",
            )
            ended = out["stop"] in ("eos", "end_of_template")
            whole = bool(
                c["answer"] and ended and v["intelligible"] and v["fidelity"] == "whole"
            )
            scores[row["id"], arm] = dict(
                split=row["split"],
                id=row["id"],
                component=row["component"],
                arm=arm,
                reviewer=role,
                card_id=ident,
                primary_sample=row["primary_sample"],
                changed_sample=row["changed_sample"],
                png=out["png"],
                stop=out["stop"],
                fidelity=v["fidelity"],
                stopped_whole=whole,
                uncertain=v["uncertain"],
                intelligible=v["intelligible"],
                reason=v["reason"],
            )
    a.require(
        set(scores)
        == {(r["id"], arm) for r in records.values() for arm in selection(r)},
        "Incomplete ballot",
    )
    return scores, blob, key, packet


def paired(rows, scores, control):
    d = Counter(dict(common=0, gains=0, losses=0, neither=0))
    diffs = []
    for r in sorted(rows, key=lambda r: r["component"].encode()):
        x, y = (scores[r["id"], arm]["stopped_whole"] for arm in ("learned", control))
        d[("neither", "losses", "gains", "common")[2 * int(x) + int(y)]] += 1
        diffs.append(int(x) - int(y))
    if not diffs:
        return dict(n=0, counts=d, delta=None, interval=None)
    a.require(
        len({r["component"] for r in rows}) == len(rows),
        "Bootstrap requires distinct components",
    )
    rng = np.random.Generator(np.random.PCG64(20261209))
    boot = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
    return dict(
        n=len(diffs),
        counts=d,
        delta=float(np.mean(diffs)),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def reduce_panel(rows, scores):
    primary = [r for r in rows if r["primary_sample"]]
    changed = [r for r in rows if r["changed_sample"]]
    counts = {}
    for arm in ARMS + ("qwen",):
        votes = [scores[r["id"], arm] for r in primary]
        counts[arm] = dict(
            n=len(votes),
            stopped_whole=sum(v["stopped_whole"] for v in votes),
            partial_or_whole=sum(v["fidelity"] in ("whole", "partial") for v in votes),
            unclear=sum(v["fidelity"] == "ungradable" for v in votes),
            uncertain=sum(v["uncertain"] for v in votes),
            stops=Counter(v["stop"] for v in votes),
        )
    transitions = {
        ctrl: paired(primary, scores, ctrl)
        for ctrl in ("nearest", "shuffled", "exchanged", "qwen")
    }
    first = {}
    for val, label in ((True, "first_gain"), (False, "first_loss")):
        first[label] = next(
            (
                r["id"]
                for r in primary
                if scores[r["id"], "learned"]["stopped_whole"] == val
                and scores[r["id"], "nearest"]["stopped_whole"] != val
            ),
            None,
        )
    adjudicated = sum(
        all(
            scores[r["id"], a]["fidelity"] != "ungradable"
            for a in ("nearest", "learned")
        )
        for r in changed
    )
    ch = paired(changed, scores, "nearest")
    formulas = {}
    for val in sorted({r["formula"] for r in primary}):
        sub = [r for r in primary if r["formula"] == val]
        formulas[val] = dict(
            n=len(sub),
            **{
                arm: sum(scores[r["id"], arm]["stopped_whole"] for r in sub)
                for arm in ("learned", "nearest")
            },
        )
    return dict(
        arms=counts,
        paired=transitions,
        passes=all(transitions[ctrl]["delta"] > 0 for ctrl in ("nearest", "exchanged")),
        changed=ch,
        changed_adjudicated=adjudicated,
        changed_repairs_qualified=adjudicated >= 8 and ch["delta"] > 0,
        first=first,
        formula=formulas,
    )


def join(primary_sha, secondary_sha):
    a.require(primary_sha != secondary_sha, "Repeated ballot")
    exact = a.read(PUB / "exact.json")
    rows = []
    for sp in ("dev", "test"):
        rows.extend(
            map(
                json.loads,
                gzip.decompress(
                    checked(PUB / (sp + ".exact.jsonl.gz"), exact["ledgers"][sp])
                ).splitlines(),
            )
        )
    records = {r["id"]: r for r in rows}
    verified = {
        role: verify_ballot(role, d, records, exact)
        for role, d in zip(ROLES, (primary_sha, secondary_sha), strict=True)
    }
    one, two = (verified[k][0] for k in ROLES)
    a.require(
        {v["card_id"] for v in one.values()}.isdisjoint(
            v["card_id"] for v in two.values()
        ),
        "Reviewer overlap",
    )
    for role, (s, blob, key, packet) in verified.items():
        a.save(PUB / ("reviewer_" + role + ".json"), blob)
        a.save(PUB / ("mapping_" + role + ".json"), a.encode(key))
        a.save(PUB / ("packet_" + role + ".json"), a.encode(packet))
    joined = list(one.values()) + list(two.values())
    a.save(PUB / "judgments.jsonl.gz", gzip_jsonl(joined))
    reports = {
        role: {
            sp: reduce_panel([r for r in rows if r["split"] == sp], vs[0])
            for sp in SPLITS
        }
        for role, vs in verified.items()
    }
    agree = {}
    for sp in SPLITS:
        pairs = {
            (v["card_id"], two[k]["card_id"]): (v, two[k])
            for k, v in one.items()
            if v["split"] == sp
        }
        agree[sp] = {
            metric: agreement([(v[metric], w[metric]) for v, w in pairs.values()])
            for metric in ("fidelity", "intelligible")
        }
        agree[sp]["whole"] = agreement(
            [
                (v["fidelity"] == "whole", w["fidelity"] == "whole")
                for v, w in pairs.values()
            ]
        )
    a.save(
        PUB / "result.json",
        a.encode(
            dict(
                reviewers=reports,
                agreement=agree,
                exact_sha256=a.hashfile(PUB / "exact.json"),
                ballots=dict(primary=primary_sha, secondary=secondary_sha),
                ledger_sha256=a.hashfile(PUB / "judgments.jsonl.gz"),
                changed_improvement={
                    sp: all(
                        report[sp]["changed_repairs_qualified"]
                        for report in reports.values()
                    )
                    for sp in SPLITS
                },
            )
        ),
    )
    print(a.hashfile(PUB / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    for flag in ("mask", "join"):
        sub = modes.add_parser(flag)
        for key in ("native", "qwen") if flag == "mask" else ("primary", "secondary"):
            sub.add_argument("--" + key + "-sha256", required=True)
    opt = p.parse_args()
    if opt.command == "mask":
        mask(opt.native_sha256, opt.qwen_sha256)
    else:
        join(opt.primary_sha256, opt.secondary_sha256)
