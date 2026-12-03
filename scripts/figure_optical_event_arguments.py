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
SERIES = ("Ink and position", "Position only")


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


def excerpt(page, boxes):
    width = sum(right - left for left, _, right, _ in boxes) + 32 * (len(boxes) - 1)
    line = Image.new("L", (width, 32), 255)
    x = 0
    for box in boxes:
        line.paste(page.crop(box), (x, 0))
        x += box[2] - box[0] + 32
    return line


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
    details, blobs, labels, cases = [], [], [], []
    archives = {a: arms[a]["files"][a + "_examples.zip"] for a in ARMS}
    archives["specimens"] = specimens["archive_sha256"]

    def add_row(
        archive, members, label, top, height, event, indices, selection=None, clause=0
    ):
        """Display the returned PNGs and independently compare each to its selected source word."""
        labels.append(dict(label=label, top=top))
        with ZipFile(FOLDER / archive) as z:
            inputs = [z.read(member) for member in members]
        with Image.open(BytesIO(inputs[0])) as page:
            page.load()
            boxes = word_boxes(page)
            if clause:
                empty_rows = [
                    y
                    for y in range(0, page.height, 32)
                    if page.crop((0, y, page.width, y + 32)).getextrema()[0] == 255
                ]
                require(
                    clause == 1 and len(empty_rows) == 1, "Unexpected sentence boundary"
                )
                boxes = [b for b in boxes if b[1] > empty_rows[0]]
            require(len(boxes) == event["n"], "Pictured word count differs")
            crop_boxes = boxes[slice(*selection)] if selection else []
            displayed = (
                compact_rows(raw_png(excerpt(page, crop_boxes)))
                if selection
                else compact_rows(inputs[0])
            )
            images = [raw_png(displayed)]
            for blob, idx in zip(inputs[1:], indices, strict=True):
                with Image.open(BytesIO(blob)) as output:
                    expected = (
                        Image.new("L", (32, 32), 255)
                        if idx == len(boxes)
                        else page.crop(boxes[idx])
                    )
                    require(
                        output.size == expected.size
                        and output.tobytes() == expected.tobytes(),
                        "Emitted crop differs from selected native source cells",
                    )
                    images.append(
                        blob if output.width == 32 else raw_png(compact_rows(blob))
                    )
        for col, (member, original, blob) in enumerate(
            zip(members, inputs, images, strict=True)
        ):
            x = (14, 461, 553)[col]
            with Image.open(BytesIO(blob)) as image:
                null = image.getextrema()[0] == 255
                scale = min(
                    (434, 83, 89)[col] / image.width,
                    height / image.height,
                    0.72 if col == 0 else 0.94,
                )
                w, h = image.width * scale, image.height * scale
            details.append(
                dict(
                    archive=archive,
                    member=member,
                    sha256=sha(original),
                    display_sha256=sha(blob),
                    null=null,
                    boxes=[list(b) for b in crop_boxes] if col == 0 else [],
                    box_css=[x, top + 15 + (height - h) / 2, w, h],
                )
            )
            blobs.append(blob)
        cases.append(dict(label=label, **event, predicted=indices))

    parent = ROOT / "references/evidence/finite_subject_writer"
    old = read(parent / "fit.json")
    roster = json.loads(
        authenticated(parent / "emissions.json", old["files"]["emissions.json"])
    )
    family = next(row for row in roster if row["family"] == 33075)
    for key, label, top, height in (
        ("full_source", "Original coordinated sentence", 219, 28),
        ("short_active", "Short active diagnostic", 264, 16),
        ("actual_reply", "Two sentences emitted by the writer", 298, 36),
    ):
        entry = arms["ink"]["band"][key]
        if key != "short_active":
            historical = (
                family["source"]
                if key == "full_source"
                else family["arms"]["ordered"]["image"]
            )
            require(
                entry["input_sha256"] == historical,
                "Band input differs from original writer archive",
            )
        members = [f"band/{key}/{v}.png" for v in ("page", *ROLES)]
        with ZipFile(FOLDER / "ink_examples.zip") as z:
            require(sha(z.read(members[0])) == entry["input_sha256"], "Wrong band page")
        predicted = [r["pred"] for r in entry["roles"]]
        require(
            predicted == [int(np.argmax(p)) for p in entry["distributions"]],
            "Band modes differ",
        )
        add_row(
            "ink_examples.zip",
            members,
            label,
            top,
            height,
            dict(
                source=key,
                n=entry["n"],
                predicate=entry["predicate"],
                gold=[r["gold"] for r in entry["roles"]],
                geometry=[r["pred"] for r in arms["geometry"]["band"][key]["roles"]],
            ),
            predicted,
            clause=entry["clause"],
        )

    for hit, kind, label, top, selection in (
        (True, "success", "First exact pair  ·  curtailing", 375, (7, 11)),
        (False, "error", "First miss  ·  wrote", 407, (23, 29)),
    ):
        i, event = next(
            (i, r)
            for i, r in enumerate(rows["ink"])
            if r["split"] == "PUD" and exact(r) == hit
        )
        key = "PUD/first_" + kind
        require(
            arms["ink"]["examples"][key]
            == dict(source=event["source"], verb=event["verb"]),
            "First held example differs from ledger",
        )
        add_row(
            "ink_examples.zip",
            [f"{key}/{v}.png" for v in ("page", *ROLES)],
            label,
            top,
            15,
            dict(
                source=event["source"],
                n=event["n"],
                predicate=event["verb"],
                gold=[r["gold"] for r in event["roles"]],
                geometry=[r["pred"] for r in rows["geometry"][i]["roles"]],
            ),
            [r["pred"] for r in event["roles"]],
            selection,
        )

    summaries = {}
    for arm in ARMS:
        outcomes = []
        for event in specimens["cases"]:
            hits = []
            for view in event["views"].values():
                roles = view["arms"][arm]["roles"]
                hit = all(
                    roles[r]["index"] == event["gold"][r]
                    and roles[r]["crop"] == view["expected_crops"][r]
                    for r in ROLES
                )
                require(hit == view["arms"][arm]["joint"], "Specimen grades differ")
                hits.append(hit)
            require(
                list(event["views"]) == ["english", "actor_yan", "actor_zhong"],
                "Unexpected view order",
            )
            outcomes.append((hits[0], all(hits[1:])))
        summary = specimens["summary"][arm]
        totals = [
            len(outcomes),
            sum(a for a, _ in outcomes),
            sum(b for _, b in outcomes),
        ]
        require(
            totals
            == [
                summary["families"],
                summary["joint_by_view"]["english"],
                summary["both_substitutions"],
            ],
            "Substitution totals differ",
        )
        summaries[arm] = totals
        if arm == "geometry":
            continue
        for success, kind, label, top, selection in (
            (True, "success", "First exact family  ·  face", 461, (1, 7)),
            (False, "failure", "First missed family  ·  follow", 495, (0, 7)),
        ):
            idx = next(i for i, (_, hit) in enumerate(outcomes) if hit == success)
            event = specimens["cases"][idx]
            require(
                all(
                    event[k] == v for k, v in summary["first_historical"][kind].items()
                ),
                "Wrong family",
            )
            view = event["views"]["actor_yan"]
            roles = view["arms"]["ink"]["roles"]
            keys = [view["source"], *(roles[r]["crop"] for r in ROLES)]
            add_row(
                "specimens.zip",
                [k + ".png" for k in keys],
                label,
                top,
                17,
                dict(
                    source=event["source_id"],
                    n=event["null_index"],
                    predicate=event["predicate"],
                    gold=[event["gold"][r] for r in ROLES],
                ),
                [roles[r]["index"] for r in ROLES],
                selection,
            )
            require(
                all(d["member"] == d["sha256"] + ".png" for d in details[-3:]),
                "Wrong specimen member",
            )

    return dict(
        file=NAME,
        result=sha(primary.read_bytes()),
        preparation=specimens["preparation_sha256"],
        arms=joined["arms"],
        archives=archives,
        specimens=sha((FOLDER / "specimens.json").read_bytes()),
        replay=sha((FOLDER / "governing_subject_replay.json").read_bytes()),
        governor={k: replay_counts["all/" + k] for k in ("governor", "preceding")},
        specimen_counts=summaries,
        counts=counts,
        annotation=annotation_totals,
        categories=[f"{s} ({counts[s][0]:,})" for s in SPLITS],
        series={
            name: [counts[s][i] for s in SPLITS] for i, name in enumerate(SERIES, 1)
        },
        labels=labels,
        cases=cases,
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
        tick=2000,
    )
    return {ext: sha((folder / (NAME + ext)).read_bytes()) for ext in EXTENSIONS}


def verify_figure():
    record, blobs = evidence()
    record["outputs"] = check(ROOT / PAPER / "figures", record, blobs)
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
            subject="Joint head positions, band source and reply, and unfamiliar participant crops",
        )
        record["outputs"] = check(stage, record, blobs)
        for ext in EXTENSIONS:
            copyfile(stage / (NAME + ext), ROOT / PAPER / "figures" / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if not parser.parse_args().verify:
        build()
    verify_figure()
