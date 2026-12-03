"""Build the marked-predicate figure from the two frozen readers and their pixels."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.figure_finite_subject import authenticated
from scripts.figure_paired_word_binding import check_exports, raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, PAPER, ROOT, compact_rows
from scripts.figure_visual_boundary_origins import render
from scripts.figure_word_derivation import read, require, sha

FOLDER = ROOT / "references/evidence/optical_event_arguments"
NAME = "Participants_of_a_marked_predicate"
RECEIPT = ROOT / PAPER / "evidence/optical_event_arguments_figure.json"
ARMS = ("ink", "geometry")
ROLES = ("actor", "undergoer")
SPLITS = ("EWT", "GUM", "PUD")


def exact(row):
    return all(r["pred"] == r["gold"] for r in row["roles"])


def word_boxes(page):
    """Each tuple locates the native cells for one word, in page order."""
    boxes = []
    for y in range(0, page.height, 32):
        cells = np.asarray(page.crop((0, y, page.width, y + 32))).reshape(32, -1, 32)
        occupied = (cells < 255).any(axis=(0, 2))
        ends = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
        boxes.extend(
            (32 * int(a), y, 32 * int(b), y + 32) for a, b in ends.reshape(-1, 2)
        )
    return boxes


def figures_sources(joined):
    prep_file = FOLDER / "preparation.json"
    arms, ledgers = {}, {}
    for arm in ARMS:
        info = arms[arm] = json.loads(
            authenticated(FOLDER / (arm + ".json"), joined["arms"][arm])
        )
        authenticated(prep_file, info["input_hashes"][str(prep_file.relative_to(ROOT))])
        archive = arm + "_examples.zip"
        authenticated(FOLDER / archive, info["files"][archive])
        ledger = arm + "_events.jsonl.gz"
        rows = gzip.decompress(
            authenticated(FOLDER / ledger, info["files"][ledger])
        ).splitlines()
        ledgers[arm] = list(map(json.loads, rows))
    counts = {}
    for split in SPLITS:
        pairs = Counter()
        for a, b in zip(ledgers["ink"], ledgers["geometry"], strict=True):
            require(
                all(
                    a[k] == b[k]
                    for k in ("source", "split", "verb", "n", "inherited", "passive")
                )
                and [v["gold"] for v in a["roles"]] == [v["gold"] for v in b["roles"]],
                "Unmatched predicates or targets",
            )
            if a["split"] == split:
                pairs[exact(a), exact(b)] += 1
        paired = dict(
            both=pairs[True, True],
            gain=pairs[True, False],
            loss=pairs[False, True],
            neither=pairs[False, False],
        )
        require(paired == joined["joint_paired"][split], "Joined count differs")
        counts[split] = [
            sum(pairs.values()),
            paired["gain"] + paired["both"],
            paired["loss"] + paired["both"],
        ]
        for i, arm in enumerate(ARMS, 1):
            m = arms[arm]["measurements"][split]["all"]
            require(
                [m["events"], m["joint"]] == [counts[split][0], counts[split][i]],
                "Arm count differs",
            )
    return arms, ledgers, counts


def route_results():
    """Recount the joined readers on the same predicates without model execution."""
    route = ROOT / "references/evidence/subject_route"
    joined = read(route / "result.json")
    fits, ledgers = {}, {}
    for arm in ARMS:
        fit = fits[arm] = json.loads(
            authenticated(route / (arm + ".json"), joined["arms"][arm])
        )
        for filename in (arm + "_examples.zip", arm + "_events.jsonl.gz"):
            authenticated(route / filename, fit["files"][filename])
        ledgers[arm] = list(
            map(
                json.loads,
                gzip.decompress(
                    (route / (arm + "_events.jsonl.gz")).read_bytes()
                ).splitlines(),
            )
        )
    signature = ("split", "source", "verb", "n", "gold", "inherited", "direct")
    panels = {}
    for ink, geo in zip(ledgers["ink"], ledgers["geometry"], strict=True):
        require(all(ink[k] == geo[k] for k in signature), "Unmatched route cases")
        original, routed, geometry = (
            answer == ink["gold"]
            for answer in (ink["direct"], ink["routed"], geo["routed"])
        )
        group = "inherited" if ink["inherited"] else "noninherited"
        for split in (ink["split"], "pooled"):
            for subset in ("all", group):
                c = panels.setdefault(split, {}).setdefault(subset, Counter())
                c.update(
                    n=1,
                    direct=int(original),
                    routed=int(routed),
                    geometry=int(geometry),
                    gain=int(routed and not original),
                    loss=int(original and not routed),
                )
    for split in ("EWT", "GUM"):
        for group, c in panels[split].items():
            require(
                all(
                    fits["ink"]["summaries"][split][group][k] == c[k]
                    for k in ("n", "direct", "routed", "gain", "loss")
                ),
                "Saved ink count differs",
            )
            require(
                fits["geometry"]["summaries"][split][group]["routed"] == c["geometry"],
                "Geometry count differs",
            )
    audit = read(route / "replay.json")
    require(
        audit["verified"]
        and not audit["mismatches"]
        and audit["result_sha256"] == sha((route / "result.json").read_bytes()),
        "Independent route audit differs",
    )
    require(
        audit["recounted_conditions"] == joined["conditions"]
        and all(joined["conditions"].values()) == joined["extend"],
        "Route decision differs",
    )
    for group in ("all", "inherited"):
        c = panels["pooled"][group]
        res = audit["counts"]["pooled"][group]["ink_vs_direct"]
        require(
            (c["direct"], c["routed"], c["gain"], c["loss"])
            == (
                res["reference_correct"],
                res["candidate_correct"],
                res["gain"],
                res["loss"],
            ),
            "Pooled recount differs",
        )
    fit = fits["ink"]
    prep_rel = str((route / "preparation.json").relative_to(ROOT))
    prep = json.loads(authenticated(ROOT / prep_rel, fit["bindings"][prep_rel]))
    require(
        prep["source_audit"]["train"]["events"] == fit["training"]["events"]
        and prep["source_audit"]["train"]["route"] == fit["training"]["routed"],
        "Training exposure differs",
    )
    choices = read(route / "band_choices.json")
    require(
        choices["answers_sha256"] == joined["arms"]["ink"]
        and choices["model_sha256"] == fit["files"]["ink.pkl"],
        "Different band selector",
    )
    top = choices["top"][:3]
    require(
        [r["index"] for r in top] == list(np.argsort(choices["masses"])[::-1][:3])
        and [r["label"] for r in top] == ["direct", "allowed", "perform"]
        and all(r["mass"] == choices["masses"][r["index"]] for r in top),
        "Band donor order differs",
    )
    for name, reading in fit["band"].items():
        require(
            (reading["routed"] == reading["gold"]) == joined["band"][name],
            "Band decision differs",
        )
    require(
        top[0]["index"] == fit["band"]["full_source"]["n"]
        and top[0]["mass"] == fit["band"]["full_source"]["p_selected"],
        "Direct mass differs from restored selection",
    )
    record = dict(
        result=sha((route / "result.json").read_bytes()),
        arms=joined["arms"],
        audit=sha((route / "replay.json").read_bytes()),
        preparation=fit["bindings"][prep_rel],
        archive=fit["files"]["ink_examples.zip"],
        band_choices=sha((route / "band_choices.json").read_bytes()),
        band_top=top,
        training=fit["training"],
        seconds=fit["fit_seconds"],
        panels=panels,
        conditions=joined["conditions"],
    )
    return route, fit, ledgers["ink"], record


def native_crop(page, boxes, index, blob):
    """Check a returned, unmodified PNG against the selected cells or blank."""
    with Image.open(BytesIO(blob)) as im:
        expected = (
            Image.new("L", (32, 32), 255)
            if index == len(boxes)
            else page.crop(boxes[index])
        )
        require(
            im.size == expected.size
            and im.mode == expected.mode
            and im.tobytes() == expected.tobytes(),
            "Returned native crop differs from source pixels",
        )


def evidence():
    primary = FOLDER / "result.json"
    joined = read(primary)
    arms, rows, counts = figures_sources(joined)
    specimens = read(FOLDER / "specimens.json")
    authenticated(FOLDER / "specimens.zip", specimens["archive_sha256"])
    authenticated(FOLDER / "preparation.json", specimens["preparation_sha256"])
    require(
        all(arms[a]["files"][a + ".pkl"] == specimens["model_sha256"][a] for a in ARMS),
        "Specimens used different readers",
    )
    replay = read(FOLDER / "governing_subject_replay.json")
    require(
        sha(primary.read_bytes()) == replay["result"],
        "Replay bound to different primary",
    )
    replay_counts = replay["arms"]["ink"]["counts"]
    passive = [
        r for r in rows["ink"] if r["passive"] and r["roles"][1]["gold"] < r["n"]
    ]
    require(
        joined["passive_expressed"]
        == dict(n=len(passive), correct=sum(map(exact, passive))),
        "Pooled passive count differs",
    )
    inherited = [r for r in rows["ink"] if r["inherited"]]
    for route in ("governor", "preceding"):
        rec = replay_counts["all/" + route]
        require(
            rec["original_correct"] == sum(map(exact, inherited))
            and rec["cases"] == len(inherited),
            "Conditional replay differs from original inherited predicates",
        )
        routed = replay["arms"]["ink"]["cases"]
        require(
            len(routed) == len(inherited)
            and rec["correct"]
            == sum(r[route]["prediction"] == r["gold"] for r in routed),
            "Conditional replay total differs",
        )
    annotation_file = FOLDER.parent / "controlled_event_subjects/coverage.json"
    annotation = read(annotation_file)
    require(
        annotation["preparation_sha256"] == specimens["preparation_sha256"],
        "Annotation input differs",
    )
    missing = sum(
        v["absent_subjects"]
        for k, v in annotation["by_file"].items()
        if "-train." not in k
    )
    annotation_totals = dict(
        unique=annotation["held_unique"],
        missing=missing,
        sha256=sha(annotation_file.read_bytes()),
    )
    route, fit, events, routed = route_results()
    require(
        fit["bindings"]["references/evidence/optical_event_arguments/ink.json"]
        == joined["arms"]["ink"],
        "Route received a different direct reader",
    )
    details, blobs, examples = [], [], {}

    def place(member, raw, display, x, y, width, height, cap, show_null=False):
        with Image.open(BytesIO(display)) as im:
            scale = min(width / im.width, height / im.height, cap)
            w, h = im.width * scale, im.height * scale
            blank = im.getextrema()[0] == 255
        details.append(
            dict(
                archive="subject_route/ink_examples.zip",
                member=member,
                sha256=sha(raw),
                display_sha256=sha(display),
                null=blank and show_null,
                box_css=[x, y + (height - h) / 2, w, h],
            )
        )
        blobs.append(display)

    with ZipFile(route / "ink_examples.zip") as z:
        for key, source_y, height in (
            ("full_source", 231, 31),
            ("actual_reply", 280, 39),
        ):
            folder = "band/" + key + "/"
            row = fit["band"][key]
            member = folder + "page.png"
            blob = z.read(member)
            require(
                sha(blob) == arms["ink"]["band"][key]["input_sha256"],
                "Band source differs from initial figure",
            )
            place(
                member,
                blob,
                raw_png(compact_rows(blob)),
                14,
                source_y,
                438,
                height,
                0.78,
            )
            with Image.open(BytesIO(blob)) as im:
                boxes = word_boxes(im)
                if row["clause"] == 1:
                    (separator,) = [
                        y
                        for y in range(0, im.height, 32)
                        if im.crop((0, y, im.width, y + 32)).getextrema()[0] == 255
                    ]
                    boxes = [b for b in boxes if b[1] > separator]
                require(len(boxes) == row["n"], "Band word count differs")
                for i, role in enumerate(ROLES):
                    member = folder + "routed_" + role + ".png"
                    crop = z.read(member)
                    require(
                        crop == z.read(folder + "direct_" + role + ".png"),
                        "Direct and learned band crops differ",
                    )
                    native_crop(im, boxes, row["routed"][i], crop)
                    place(
                        member,
                        crop,
                        crop,
                        461 + 93 * i,
                        source_y,
                        90,
                        height,
                        0.76,
                        True,
                    )

        for split, kind, source_y, out_y in (
            ("GUM", "gain", 365, 411),
            ("EWT", "loss", 458, 505),
        ):
            gain = kind == "gain"
            row = next(
                r
                for r in events
                if r["split"] == split
                and (r["direct"] != r["gold"]) == gain
                and (r["routed"] == r["gold"]) == gain
            )
            key = split + "/first_" + kind
            require(
                row == fit["examples"][key], "Not the first within-split joint outcome"
            )
            examples[key] = row
            member = key + "/page.png"
            blob = z.read(member)
            place(member, blob, raw_png(compact_rows(blob)), 14, source_y, 630, 42, 0.8)
            with Image.open(BytesIO(blob)) as im:
                boxes = word_boxes(im)
                require(len(boxes) == row["n"], "Wrong example page")
                for method in ("direct", "routed"):
                    for i, role in enumerate(ROLES):
                        member = key + "/" + method + "_" + role + ".png"
                        crop = z.read(member)
                        native_crop(im, boxes, row[method][i], crop)
                        if role == "actor":
                            place(
                                member,
                                crop,
                                crop,
                                92 if method == "direct" else 281,
                                out_y,
                                182,
                                22,
                                0.69,
                                True,
                            )
                        elif method == "routed":
                            require(
                                crop == z.read(key + "/direct_undergoer.png"),
                                "Two undergoer crops differ",
                            )
                            place(member, crop, crop, 599, out_y, 45, 22, 0.69, True)

    summaries = {}
    for arm in ARMS:
        english, swapped = 0, 0
        for event in specimens["cases"]:
            hits = {}
            for key, view in event["views"].items():
                roles = view["arms"][arm]["roles"]
                hits[key] = all(
                    roles[r]["index"] == event["gold"][r]
                    and roles[r]["crop"] == view["expected_crops"][r]
                    for r in ROLES
                )
            english += hits["english"]
            swapped += hits["actor_yan"] and hits["actor_zhong"]
        totals = [len(specimens["cases"]), english, swapped]
        s = specimens["summary"][arm]
        require(
            totals
            == [s["families"], s["joint_by_view"]["english"], s["both_substitutions"]],
            "Specimen totals differ",
        )
        summaries[arm] = totals
    groups = [routed["panels"][s]["inherited"] for s in ("EWT", "GUM", "pooled")]
    return dict(
        file=NAME,
        result=sha(primary.read_bytes()),
        preparation=specimens["preparation_sha256"],
        arms=joined["arms"],
        specimens=sha((FOLDER / "specimens.json").read_bytes()),
        replay=sha((FOLDER / "governing_subject_replay.json").read_bytes()),
        governor={k: replay_counts["all/" + k] for k in ("governor", "preceding")},
        annotation=annotation_totals,
        specimen_counts=summaries,
        counts=counts,
        route=routed,
        examples=examples,
        categories=[
            f"{s} ({c['n']})"
            for s, c in zip(("EWT", "GUM", "Combined"), groups, strict=True)
        ],
        series={
            name: [c[key] for c in groups]
            for name, key in (("Direct reader", "direct"), ("Learned route", "routed"))
        },
        details=details,
    ), blobs


def check(folder, record, blobs):
    check_exports(
        folder,
        record["series"],
        record["details"],
        blobs,
        name=NAME,
        categories=record["categories"],
        tick=80,
    )
    return {ext: sha((folder / (NAME + ext)).read_bytes()) for ext in EXTENSIONS}


def example_files(record, *, publish=False):
    archive = ROOT / "references/evidence/subject_route/ink_examples.zip"
    authenticated(archive, record["route"]["archive"])
    destination = ROOT / PAPER / "evidence/subject_route_examples"
    with ZipFile(archive) as z:
        for case in record["examples"]:
            for name in (
                "page",
                "direct_actor",
                "direct_undergoer",
                "routed_actor",
                "routed_undergoer",
            ):
                member = case + "/" + name + ".png"
                output = destination / member
                if publish:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(z.read(member))
                require(
                    output.read_bytes() == z.read(member),
                    "Linked example differs from archive",
                )


def verify_figure():
    record, blobs = evidence()
    record["outputs"] = check(ROOT / PAPER / "figures", record, blobs)
    example_files(record)
    require(record == read(RECEIPT), "Figure receipt differs")
    return record, blobs


def build():
    record, blobs = evidence()
    with TemporaryDirectory(prefix="ilm-event-arguments-figure-") as tmp:
        stage = Path(tmp)
        for i, blob in enumerate(blobs):
            (stage / f"{i}.png").write_bytes(blob)
        (stage / "comparison.json").write_text(json.dumps(record))
        render(
            stage,
            record["details"],
            record["series"],
            name=NAME,
            categories=record["categories"],
            slide=Path(__file__).with_suffix(".mjs").read_text(),
            title="Reading the participants of a marked predicate",
            subject="Direct reading and learned subject reuse on new marked predicates",
        )
        record["outputs"] = check(stage, record, blobs)
        for ext in EXTENSIONS:
            copyfile(stage / (NAME + ext), ROOT / PAPER / "figures" / (NAME + ext))
        example_files(record, publish=True)
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if not parser.parse_args().verify:
        build()
    verify_figure()
