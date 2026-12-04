"""Independently recount the original native answers, option choices and sealed reading ballots."""

import argparse
from collections import Counter
import gzip
import json
import math
from zipfile import ZipFile

from scripts import assess_visual_usage as a
from scripts import reserve_visual_word_translation as reg
from scripts import score_visual_word_translation as score
from scripts.reserve_visual_sentence_translation import checked
from scripts.verify_visual_ordered_translation_assessment import decoded
from PIL import Image
from io import BytesIO


def check_meanings(result, batches, ids):
    cases, pixels, _ = batches["external"]
    panel = [c for c in cases if c["id"] in ids]
    totals = {}
    with ZipFile(reg.PUBLIC / "specimens.zip") as selected, ZipFile(
        score.archive_path("external")
    ) as frozen:
        a.require(
            set(selected.namelist()) == set(result["specimen_pngs"]),
            "Specimen inventory differs",
        )
        for name, digest in result["specimen_pngs"].items():
            a.require(
                selected.read(name) == frozen.read(digest + ".png"), "Edited specimen"
            )
    for role, digest in result["ballots"].items():
        prefix = reg.PUBLIC / "review" / role
        ballot = json.loads(checked(prefix / "ballot.json", digest))
        mapping = a.read(prefix / "mapping.json")["mapping"]
        packet = {
            v["id"]: v
            for v in json.loads(
                checked(prefix / "packet.json", ballot["packet_sha256"])
            )["cards"]
        }
        rows = {c["id"]: c for c in panel}
        whole = {k: set() for k in score.ARMS}
        assigned = set()
        for v in ballot["votes"]:
            card = packet[v["id"]]
            target = mapping[v["id"]]
            ident = target["source_id"]
            for arm in target["arms"]:
                reply = rows[ident]["arms"][arm]
                a.require(
                    (ident, arm) not in assigned
                    and pixels[card["answer_png"]] == pixels[reply["png"]]
                    and card["source_png"] == rows[ident]["source"],
                    "Repeated or altered card",
                )
                assigned.add((ident, arm))
                if (
                    reply["length"]
                    and reply["stop"] == "eos"
                    and v["fidelity"] == "supported"
                    and [
                        v[k]
                        for k in (
                            "complete",
                            "specific",
                            "grammatical",
                            "unsupported",
                            "omission",
                        )
                    ]
                    == ["yes", "yes", "yes", "no", "no"]
                ):
                    whole[arm].add(ident)
        a.require(
            len(assigned) == len(score.ARMS) * len(panel),
            "Incomplete reconstructed votes",
        )
        t = result["readers"][role]
        for arm, group in whole.items():
            a.require(
                len(group) == t["arms"][arm]["all"]["stopped_whole"],
                "Whole count differs",
            )
            if arm != "four_step":
                wins = whole["four_step"] - group
                losses = group - whole["four_step"]
                p = t["paired"][arm]["all"]
                a.require(
                    (p["gains"], p["losses"], p["both"], p["neither"])
                    == (
                        len(wins),
                        len(losses),
                        len(group & whole["four_step"]),
                        len(ids - (group | whole["four_step"])),
                    ),
                    "Paired counts differ",
                )
                for name, diff in (("gain", wins), ("loss", losses)):
                    first = next((c["id"] for c in panel if c["id"] in diff), None)
                    a.require(
                        t["first"][f"first_{name}_vs_{arm}"] == first,
                        "Specimen selection differs",
                    )
        totals[role] = dict(
            card_count=len(packet),
            arm_instances=len(assigned),
            whole={k: len(v) for k, v in whole.items()},
        )
    return totals


def numeric(batches, receipt, seal):
    from scripts.etym import prepare_kaikki_chinese_senses as data
    from scripts.etym import word_translation_sources as fresh

    ledgers = {}
    for name, h in receipt["files"].items():
        ledgers[name] = list(
            map(json.loads, gzip.decompress(checked(reg.PUBLIC / name, h)).splitlines())
        )
    counts = Counter()
    cases, _, _ = batches["external"]
    refs = fresh.references(
        freeze_path=score.RELEASE / "freeze.json", freeze_sha256=seal
    )
    with ZipFile(score.archive_path("external")) as images:
        for c, ref, r in zip(cases, refs, ledgers["external.jsonl.gz"], strict=True):
            a.require(r["id"] == c["id"] == ref.id, "External source mismatch")
            originals = set()
            for b in ref.target_pngs:
                with Image.open(BytesIO(b)) as im:
                    originals.add((im.size, im.tobytes()))
            for arm, f in c["arms"].items():
                ok = f["stop"] == "eos" and decoded(images, f["png"]) in originals
                a.require(ok == r["arms"][arm]["exact"], "External exact mismatch")
                counts[arm] += ok
    local = Counter()
    boards, _, _ = batches["kaikki"]
    with ZipFile(score.archive_path("kaikki")) as images:
        for c, ref, r in zip(
            boards, data.dev_refs(), ledgers["kaikki.jsonl.gz"], strict=True
        ):
            t = ref["targets"]
            a.require(
                r["id"] == ref["id"] == c["id"] and r["targets"] == t,
                "Kaikki source mismatch",
            )
            for q, gold, rec in zip(c["examples"], t, r["free"], strict=True):
                true = decoded(images, c["candidates"][gold]["png"])
                for arm in score.FREE:
                    f = q[arm]
                    ok = f["stop"] == "eos" and decoded(images, f["png"]) == true
                    a.require(
                        ok == rec["response"][arm]["exact"],
                        "Kaikki gloss exact differs",
                    )
                    local[arm] += ok
            for fit_name, hfield, qfield in (
                ("genuine", "head_scores", "scores"),
                ("permuted", "head_permuted_scores", "permuted_scores"),
            ):
                for label, field in (
                    ("strict", "strict_score"),
                    ("collapsed", "score"),
                ):
                    head = [x[field] for x in c[hfield]]
                    cond = [[s[field] for s in q[qfield]] for q in c["examples"]]
                    cal = [
                        [
                            v - h if v is not None and h is not None else None
                            for v, h in zip(row, head, strict=True)
                        ]
                        for row in cond
                    ]
                    for method, matrix in (
                        ("calibrated", cal),
                        ("exchange_calibrated", cal[::-1]),
                        ("head_only", [head, head]),
                        ("conditional", cond),
                        ("first", [[0, 0], [0, 0]]),
                    ):
                        stored = r["readout"][fit_name][label][method]
                        selected = [
                            max(
                                range(2),
                                key=lambda i: row[i]
                                if row[i] is not None
                                else -math.inf,
                            )
                            for row in matrix
                        ]
                        hits = [i == j for i, j in zip(selected, t, strict=True)]
                        a.require(
                            selected == stored["choices"]
                            and all(hits) == stored["both"]
                            and sum(hits) == stored["individual"],
                            "Independent choice differs",
                        )
                        margin = (
                            math.fsum(
                                matrix[i][t[i]] - matrix[i][1 - t[i]] for i in (0, 1)
                            )
                            if all(v is not None for row in matrix for v in row)
                            else None
                        )
                        a.require(margin == stored["D"], "Independent D differs")
                        local["/".join((fit_name, label, method, "both"))] += all(hits)
    for mode, n in counts.items():
        a.require(
            n == receipt["external"]["arms"][mode]["exact"], "External totals differ"
        )
    for mode in score.FREE:
        a.require(
            local[mode] == receipt["kaikki"]["free"][mode]["exact"],
            "Free totals differ",
        )
    for fit_name, scoring in receipt["kaikki"]["readout"].items():
        for label, methods in scoring.items():
            for method, stats in methods.items():
                a.require(
                    stats["both"] == local["/".join((fit_name, label, method, "both"))],
                    "Choice totals differ",
                )
    return dict(external=counts, kaikki=local)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("freeze", "reservation", "scores", "meaning"):
        p.add_argument("--" + arg + "-sha256", required=True)
    args = p.parse_args()
    batches, res = score.load_release(args.freeze_sha256, args.reservation_sha256)
    result = json.loads(checked(reg.PUBLIC / "meaning.json", args.meaning_sha256))
    scores = json.loads(checked(reg.PUBLIC / "scores.json", args.scores_sha256))
    a.require(
        scores["freeze_sha256"] == result["freeze_sha256"] == args.freeze_sha256,
        "Changed freeze",
    )
    for name, h in result["files"].items():
        score.pin(reg.PUBLIC / name, h)
    measured = numeric(batches, scores, args.freeze_sha256)
    votes = check_meanings(result, batches, {r["id"] for r in res["panel"]})
    out = reg.PUBLIC / "recount.json"
    a.save(
        out,
        a.encode(
            dict(
                meaning_sha256=args.meaning_sha256,
                scores_sha256=args.scores_sha256,
                counts=measured,
                ballots=votes,
            )
        ),
    )
    print(a.hashfile(out))


if __name__ == "__main__":
    main()
