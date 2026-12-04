"""Recount stopped exact translations from decoded PNG bytes and whole meanings from sealed ballots."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts import assess_visual_usage as a
from scripts import reserve_visual_ordered_translation as reg
from scripts import score_visual_ordered_translation as score


def decoded(archive, digest):
    raw = archive.read(digest + ".png")
    a.require(sha256(raw).hexdigest() == digest, "Image archive address changed")
    with Image.open(BytesIO(raw)) as im:
        a.require(im.mode == "L" and im.height == 32, "Non-native image")
        return im.size, im.tobytes()


def check_wording(signed):
    results = {}
    path = (
        reg.ROOT / "artifacts/visual_ordered_translation_assessment/english_codec.zip"
    )
    score.pin(path, signed["english_codec_sha256"])
    with ZipFile(path) as gold:
        for cohort in score.COHORTS:
            summary = signed["cohorts"][cohort]
            data = gzip.decompress(
                reg.checked(
                    reg.PUBLIC / (cohort + ".jsonl.gz"), summary["ledger_sha256"]
                )
            )
            rows = list(map(json.loads, data.splitlines()))
            exact = Counter()
            english = 0
            cross = Counter()
            with ZipFile(score.archive_path(cohort)) as frozen:
                for row in rows:
                    surfaces = []
                    matches = []
                    for record in row["targets"]:
                        surface = decoded(gold, record["target_png"])
                        surfaces.append(surface)
                        rec = record["reconstruction"]
                        yes = (
                            decoded(gold, rec["png"]) == surface
                            and rec["stop"] == "eos"
                        )
                        a.require(yes == rec["exact"], "English-code exact differs")
                        matches.append(yes)
                        english += yes
                    a.require(
                        any(matches) == row["english_any"],
                        "English alternatives grouped incorrectly",
                    )
                    for mode, f in row["arms"].items():
                        surface = decoded(frozen, f["png"])
                        yes = (
                            surface in surfaces
                            and f["stop"] == "eos"
                            and surface[0][0] != 1
                        )
                        a.require(
                            yes == f["exact"], "Chinese-conditioned exact differs"
                        )
                        exact[mode] += yes
                    cross[any(matches), row["arms"]["ordered"]["exact"]] += 1
            totals = summary["all"]
            a.require(
                english == totals["english_exact"]
                and all(totals["arms"][k]["exact"] == v for k, v in exact.items()),
                "Aggregate differs",
            )
            for name, pair in zip(
                ("both", "english_only", "chinese_only", "neither"),
                ((True, True), (True, False), (False, True), (False, False)),
                strict=True,
            ):
                a.require(
                    totals[name] == cross[pair], "Codec/Chinese cross-tab differs"
                )
            results[cohort] = dict(
                sources=len(rows),
                attachments=sum(len(r["targets"]) for r in rows),
                english_exact=english,
                source_exact=exact,
            )
    return results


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
        ballot = json.loads(reg.checked(prefix / "ballot.json", digest))
        mapping = a.read(prefix / "mapping.json")["mapping"]
        packet = {
            v["id"]: v
            for v in json.loads(
                reg.checked(prefix / "packet.json", ballot["packet_sha256"])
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
        a.require(len(assigned) == 4 * len(panel), "Incomplete reconstructed votes")
        t = result["readers"][role]
        for arm, group in whole.items():
            a.require(
                len(group) == t["arms"][arm]["all"]["stopped_whole"],
                "Whole count differs",
            )
            if arm != "ordered":
                wins = whole["ordered"] - group
                losses = group - whole["ordered"]
                p = t["paired"][arm]["all"]
                a.require(
                    (p["gains"], p["losses"], p["both"], p["neither"])
                    == (
                        len(wins),
                        len(losses),
                        len(group & whole["ordered"]),
                        len(ids - (group | whole["ordered"])),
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("freeze", "reservation", "scores", "meaning"):
        p.add_argument("--" + arg + "-sha256", required=True)
    args = p.parse_args()
    batches, res = score.load_release(args.freeze_sha256, args.reservation_sha256)
    scores = json.loads(reg.checked(reg.PUBLIC / "scores.json", args.scores_sha256))
    meaning = json.loads(reg.checked(reg.PUBLIC / "meaning.json", args.meaning_sha256))
    a.require(
        scores["freeze_sha256"] == meaning["freeze_sha256"] == args.freeze_sha256,
        "Freeze differs",
    )
    for name, digest in meaning["files"].items():
        score.pin(reg.PUBLIC / name, digest)
    numeric = check_wording(scores)
    votes = check_meanings(meaning, batches, {r["id"] for r in res["panel"]})
    a.save(
        reg.PUBLIC / "recount.json",
        a.encode(
            dict(
                scores_sha256=args.scores_sha256,
                meaning_sha256=args.meaning_sha256,
                native=numeric,
                ballots=votes,
            )
        ),
    )


if __name__ == "__main__":
    main()
