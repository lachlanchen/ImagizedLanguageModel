"""Independently recompute TLA exact and whole-credit decisions from the frozen sources, pixels and ballots."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

from scripts import assess_visual_usage as a
from scripts.etym import tla_translation_data as data
from scripts.reserve_tla_translation import PUB, ROOT, SPLITS, checked
from scripts.review_tla_translation import zip_bytes

NATIVE = ROOT / "references/evidence/tla_translation"
QWEN = ROOT / "references/evidence/tla_qwen_translation"
ARMS = ("learned", "nearest", "shuffled", "exchanged")


def rows(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def recount(native_sha, qwen_sha, primary_sha, secondary_sha):
    for path, h in ((NATIVE, native_sha), (QWEN, qwen_sha)):
        seal = json.loads(checked(path / "freeze.json", h))
        for name, v in seal["files"].items():
            a.require(a.hashfile(path / name) == v, "Release file changed")
    res = a.read(PUB / "result.json")
    exact = json.loads(checked(PUB / "exact.json", res["exact_sha256"]))
    a.require(
        exact["native_sha256"] == native_sha and exact["qwen_sha256"] == qwen_sha,
        "Mixed emissions",
    )
    grades = rows(PUB / "judgments.jsonl.gz")
    a.require(
        a.hashfile(PUB / "judgments.jsonl.gz") == res["ledger_sha256"],
        "Joined grades changed",
    )
    trained = {r.target for r in data.train()}
    ballots = {}
    for role, d in (("primary", primary_sha), ("secondary", secondary_sha)):
        raw = json.loads(checked(PUB / ("reviewer_" + role + ".json"), d))
        packet = json.loads(
            checked(PUB / ("packet_" + role + ".json"), raw["packet_sha256"])
        )
        a.require(
            d == res["ballots"][role]
            and [r["id"] for r in packet["cards"]] == [v["id"] for v in raw["votes"]],
            "Independent ballot enrolment differs",
        )
        ballots[role] = {
            c["id"]: (c, v) for c, v in zip(packet["cards"], raw["votes"], strict=True)
        }
    census = {}
    specimens = {}
    members = {}
    qraw = a.read(QWEN / "responses.json")["cases"]
    q = {v["id"]: v for v in qraw}
    for split, pref in SPLITS.items():
        emit = a.read(NATIVE / (pref + "emissions.json"))["cases"]
        gold = data.references(
            split, freeze_path=NATIVE / "freeze.json", freeze_sha256=native_sha
        )
        ledger = rows(PUB / (split + ".exact.jsonl.gz"))
        claims = {}
        winners = {role: {} for role in ballots}
        native_exact = Counter()
        with ZipFile(NATIVE / (pref + "pixels.zip")) as z:
            for c, g, r in zip(emit, gold, ledger, strict=True):
                ident = c["id"]
                a.require(ident == r["id"] == g.id, "Source order changed")
                # The text-to-PNG route provides an independent physical target surface.
                target = {
                    data.read(data.render_png(e["target_text"])) for e in g.entries
                }
                a.require(
                    target == set(g.alternatives), "Authentic alternative missing"
                )
                for arm, v in c["arms"].items():
                    b = z.read(v["png"] + ".png")
                    seq = data.read(b)
                    hit = bool(seq and v["stop"] == "end_of_template" and seq in target)
                    expect = r["arms"][arm]
                    a.require(
                        sha256(b).hexdigest() == v["png"] == expect["png"]
                        and hit == expect["exact"]
                        and (seq in trained) == expect["stored"],
                        "Exact score mismatch",
                    )
                    native_exact[arm] += hit
                if r["primary_sample"] or r["changed_sample"]:
                    claims[ident] = r
            for v in grades:
                if v["split"] != split:
                    continue
                ident, arm, role = v["id"], v["arm"], v["reviewer"]
                r = claims[ident]
                card, vote = ballots[role][v["card_id"]]
                answer = r["arms"][arm]
                stop = q[ident]["stop"] if arm == "qwen" else answer["stop"]
                displayed = " ".join(answer["text"].split())
                valid = (
                    bool(displayed)
                    and stop in ("eos", "end_of_template")
                    and vote["intelligible"]
                    and vote["fidelity"] == "whole"
                )
                a.require(
                    card["source_png"] == r["source"]
                    and card["answer"] == displayed
                    and vote["reason"] == v["reason"]
                    and valid == v["stopped_whole"]
                    and (ident, arm) not in winners[role],
                    "Vote/PNG/termination join differs",
                )
                winners[role][ident, arm] = int(valid)
            picked = {}
            primary = [r for r in claims.values() if r["primary_sample"]]
            changed = [r for r in claims.values() if r["changed_sample"]]
            for role, hits in winners.items():
                stat = res["reviewers"][role][split]
                for arm, stats in stat["arms"].items():
                    a.require(
                        len(primary) == stats["n"]
                        and sum(hits[r["id"], arm] for r in primary)
                        == stats["stopped_whole"],
                        "Representative credits differ",
                    )
                for arm in ("shuffled", "nearest", "exchanged", "qwen"):
                    diffs = [
                        hits[r["id"], "learned"] - hits[r["id"], arm] for r in primary
                    ]
                    tab = stat["paired"][arm]["counts"]
                    a.require(
                        tab["gains"] == diffs.count(1)
                        and tab["losses"] == diffs.count(-1),
                        "Transitions differ",
                    )
                diffs = [
                    hits[r["id"], "learned"] - hits[r["id"], "nearest"] for r in changed
                ]
                a.require(
                    stat["changed"]["n"] == len(diffs)
                    and stat["changed"]["counts"]["gains"] == diffs.count(1)
                    and stat["changed"]["counts"]["losses"] == diffs.count(-1),
                    "Changed-case outcomes differ",
                )
                if role == "primary":
                    for name, test in (
                        ("first_gain", lambda learned, nearest: learned > nearest),
                        ("first_loss", lambda learned, nearest: learned < nearest),
                        ("first_whole", lambda learned, nearest: learned == 1),
                        ("first_miss", lambda learned, nearest: learned == 0),
                        ("first_gain_vs_exchanged", lambda own, control: own > control),
                        ("first_loss_vs_exchanged", lambda own, control: own < control),
                    ):
                        row = next(
                            (
                                r
                                for r in primary
                                if test(
                                    hits[r["id"], "learned"],
                                    hits[
                                        r["id"],
                                        "exchanged"
                                        if name.endswith("_exchanged")
                                        else "nearest",
                                    ],
                                )
                            ),
                            None,
                        )
                        if name in stat["first"]:
                            a.require(
                                stat["first"][name] == (row["id"] if row else None),
                                "First transition differs",
                            )
                        picked[name] = None
                        if row:
                            paths = {}
                            for item, h in (
                                ("source", row["source"]),
                                *((arm, row["arms"][arm]["png"]) for arm in ARMS),
                            ):
                                entry = split + "/" + name + "/" + item + ".png"
                                members[entry] = z.read(h + ".png")
                                paths[item] = entry
                            with ZipFile(QWEN / "pixels.zip") as comparator:
                                h = row["arms"]["qwen"]["png"]
                                entry = split + "/" + name + "/qwen.png"
                                members[entry] = comparator.read(h + ".png")
                                paths["qwen"] = entry
                            for i, e in enumerate(row["references"]):
                                role_name = f"reference_{i+1}"
                                entry = split + "/" + name + "/" + role_name + ".png"
                                members[entry] = data.render_png(e["text"])
                                paths[role_name] = entry
                            picked[name] = dict(
                                id=row["id"],
                                source=row["source"],
                                paths=paths,
                                references=row["references"],
                                learned_text=row["arms"]["learned"]["text"],
                                nearest_text=row["arms"]["nearest"]["text"],
                            )
        a.require(
            all(
                exact["cohorts"][split]["counts"][arm]["exact"] == n
                for arm, n in native_exact.items()
            ),
            "Exact totals differ",
        )
        census[split] = dict(
            full=len(emit),
            primary=len(primary),
            changed=len(changed),
            native_instances=4 * len(emit),
            native_exact=native_exact,
            reviewer_instances={role: len(d) for role, d in winners.items()},
        )
        specimens[split] = picked
    a.save(PUB / "specimens.zip", zip_bytes(members))
    a.save(PUB / "specimens.json", a.encode(specimens))
    a.save(
        PUB / "recount.json",
        a.encode(
            dict(
                census=census,
                result_sha256=a.hashfile(PUB / "result.json"),
                specimens_sha256=a.hashfile(PUB / "specimens.zip"),
                addresses_sha256=a.hashfile(PUB / "specimens.json"),
                code_sha256=a.hashfile(__file__),
            )
        ),
    )
    print(census)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "qwen", "primary", "secondary"):
        p.add_argument("--" + k + "-sha256", required=True)
    o = p.parse_args()
    recount(o.native_sha256, o.qwen_sha256, o.primary_sha256, o.secondary_sha256)
