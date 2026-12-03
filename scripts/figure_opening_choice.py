"""Assemble the archived typeface and opening-choice results for the reading edition."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import shutil

from PIL import Image

from scripts.figure_clause_splice import clauses, png
from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

EVIDENCE = ROOT / "references/evidence"
HISTORY = EVIDENCE / "history_prompt_face"
CHOICE = EVIDENCE / "opening_choice"
ARMS = ("choice", "no_bank", "splice", "boundary")
METRICS = ("grammar", "meaning", "complete")


def file_hash(path):
    return sha(path.read_bytes())


def put_image(record, blobs, archive, member, case, label, area, *, native=False):
    original = archive.read(member)
    require(sha(original) + ".png" == member, "Native image digest differs")
    with Image.open(BytesIO(original)) as im:
        original_size = im.size
    data, size = original, original_size
    if not native:
        compact = compact_rows(original)
        data, size = raw_png(compact), compact.size
    x, y, w, h = area
    scale = min(w / size[0], h / size[1], 1)
    width, height = size[0] * scale, size[1] * scale
    record["details"].append(
        dict(
            case=case,
            label=label,
            member=member,
            original_size=list(original_size),
            display_sha256=sha(data),
            box_css=[x, y + (h - height) / 2, width, height],
        )
    )
    blobs.append(data)


def history_material():
    result = read(HISTORY / "result.json")
    trials = read(HISTORY / "trials.json")
    table = [["English", "Raw", "Norm.", "Chinese", "Raw", "Norm."]]
    for en, zh, en_label, zh_label in [
        ("native", "native", "Native", "Native"),
        ("serif", "ukai", "Serif", "UKai"),
        ("mono", "uming", "Mono", "UMing"),
    ]:
        row = []
        for key, label in (("en/" + en, en_label), ("zh/" + zh, zh_label)):
            group = result["totals"][key]
            cases = [r for r in trials if r["lang"] + "/" + r["face"] == key]
            require(
                len(cases) == group["rendered"] == 96 and group["frames"] == 10,
                "Unexpected face panel",
            )
            for mode in ("raw", "optical"):
                for r in cases:
                    a = r[mode]
                    require(
                        a["exact"] == (a["stopped"] and a["output"] == r["target"]),
                        "Image and stop disagree",
                    )
                require(
                    sum(r[mode]["exact"] for r in cases) == group[mode]["exact"],
                    "Exact face total differs",
                )
            for kind, old, new in (("gain", False, True), ("loss", True, False)):
                changed = [
                    r
                    for r in cases
                    if (r["raw"]["exact"], r["optical"]["exact"]) == (old, new)
                ]
                require(
                    len(changed) == group[kind]
                    and next(iter(changed), None) == group["first_" + kind],
                    "Face pair order differs",
                )
            row.extend(
                [label, str(group["raw"]["exact"]), str(group["optical"]["exact"])]
            )
        table.append(row)
    record = dict(
        file="Reading_a_historical_request_across_typefaces",
        table=table,
        result=file_hash(HISTORY / "result.json"),
        trials=file_hash(HISTORY / "trials.json"),
        archive=file_hash(HISTORY / "images.zip"),
        page=file_hash(HISTORY / "page.png"),
        details=[],
        linked={},
        notes="Exact pictured reply and learned stop for 96 assignments of ten frames per language on one known Hanziyuan page for 言. Left, raw and normalized requests. Right, first UKai gain and first native Chinese loss. Source: references/evidence/history_prompt_face/{result.json,trials.json,images.zip}.",
    )
    require(
        record["page"]
        == result["files"]["models/page_inventory/examples/catalogue-yan/page.png"]
        and record["archive"] == result["archives"]["images.zip"],
        "History source differs",
    )
    labels = [
        [
            "d   Exact replies on one page across question typefaces",
            0,
            0,
            654,
            21,
            17,
            "head",
        ],
        ["96 assignments per face and language", 1, 26, 350, 17, 12, "axis"],
        ["First UKai gain", 409, 27, 124, 18, 13, "head"],
        ["First native loss", 533, 27, 121, 18, 13, "head"],
        ["Raw", 348, 67, 56, 17, 13, "axis"],
        ["Norm.", 348, 106, 58, 17, 13, "axis"],
        [
            "e   Changing the scope of a UMing question on the same page",
            0,
            149,
            654,
            21,
            17,
            "head",
        ],
        ["Bronze only", 1, 173, 114, 16, 13, "axis"],
        ["Full history and gloss", 117, 173, 535, 16, 13, "axis"],
    ]
    record["layout"] = dict(
        width=656,
        height=215,
        labels=labels,
        table=dict(x=0, y=48, columns=[68, 44, 54, 75, 44, 54], height=88, size=12),
    )
    blobs = []
    with ZipFile(HISTORY / "images.zip") as z:
        for n in z.namelist():
            require(sha(z.read(n)) + ".png" == n, "Archive member digest differs")
        for key, kind, x in (("zh/ukai", "gain", 409), ("zh/native", "loss", 533)):
            trial = result["totals"][key]["first_" + kind]
            case = key.split("/")[1] + "_first_" + kind
            for label, member in (
                ("question", trial["input"]),
                ("target", trial["target"]),
                ("raw", trial["raw"]["output"]),
                ("normalized", trial["optical"]["output"]),
            ):
                record["linked"][case + "/" + label + ".png"] = member
            for y, mode in ((56, "raw"), (95, "optical")):
                put_image(
                    record, blobs, z, trial[mode]["output"], case, mode, (x, y, 117, 34)
                )
    record["scope"] = scope_outcomes()
    record["notes"] += (
        " Panel e reproduces the complete, unmodified output files of the normalized shared reader for contrast zh-03 on the catalogue page for 言. Both answers stopped. Original archive: references/evidence/history_scope_transfer/images.zip."
    )
    folder = EVIDENCE / "history_scope_transfer"
    with ZipFile(folder / "images.zip") as archive:
        for task, x, cells in (("bronze", 1, 5), ("full", 117, 38)):
            member = record["scope"]["uming_replies"][task]
            # Both outputs use the same scale and keep their original cell spacing.
            put_image(
                record,
                blobs,
                archive,
                member,
                "zh-03/uming/yan",
                task,
                (x, 193, cells * 14, 17),
                native=True,
            )
            require(
                record["details"][-1]["original_size"] == [32 * cells, 32],
                "Scope output length differs",
            )
    return record, blobs


def scope_outcomes():
    folder = EVIDENCE / "history_scope_transfer"
    actual = read(folder / "result.json")
    scores = read(folder / "scores.json")
    require(
        actual["images_sha256"] == file_hash(folder / "images.zip")
        and actual["prediction_sha256"] == file_hash(folder / "predictions.json"),
        "Scope assets differ",
    )
    for face, measured in actual["totals"].items():
        rows = [r for r in scores if r["lang"] + "/" + r["face"] == face]
        require(
            len(rows) == 36 and len({r["page"] for r in rows}) == 3,
            "Scope cohort differs",
        )
        for arm, total in measured["exact"].items():
            by_pair = {}
            for r in rows:
                answer = r["arms"][arm]
                by_pair.setdefault(r["pair"], []).append(
                    answer["stopped"] and answer["output"] == r["target"]
                )
            require(
                all(len(v) == 6 for v in by_pair.values()) and len(by_pair) == 6,
                "Incomplete scope pair",
            )
            require(
                sum(sum(v) for v in by_pair.values()) == total
                and sum(all(v) for v in by_pair.values())
                == measured["correct_pairs"][arm],
                "Scope recount differs",
            )
    failure_path = EVIDENCE / "history_scope_failure/decomposition.json"
    audit = read(failure_path)
    for name, digest in audit["input_sha256"].items():
        require(file_hash(folder / name) == digest, "Scope audit input differs")
    categories = Counter()
    for frame in audit["frames"]:
        shared = frame["arms"]["normalized_shared"]
        first, second = shared["requests"]
        # The intended cue must give the exact target and a stop on each page.
        for request in frame["requests"]:
            vector = audit["response_map"][str(request["intended"])]
            require(
                vector == [[target, True] for target in request["target"]],
                "Intended cue output differs",
            )
        if first["exact"] and second["exact"]:
            category = "success"
        elif first["cue"] == second["cue"]:
            require(
                not any(frame["equal_targets"].values()),
                "Common cue with equal targets",
            )
            category = "common_cue_different_targets"
        elif any(q["cue"] != q["intended"] for q in shared["requests"]):
            category = "wrong_cue_on_failed_request"
        else:
            category = "intended_cue_physical"
        require(category == shared["stage"], "Failure classification differs")
        categories[category] += 1
    pooled = audit["tables"]["pooled"]
    require(
        len({f["key"] for f in audit["frames"]}) == pooled["n"] == 36
        and categories == Counter(pooled["normalized_shared"]["stages"]),
        "Failure totals differ",
    )
    replies = {}
    with ZipFile(folder / "images.zip") as archive:
        for task in ("bronze", "full"):
            (row,) = (
                r
                for r in scores
                if (r["pair"], r["face"], r["page"], r["scope"])
                == ("zh-03", "uming", "yan", task)
            )
            member = row["arms"]["normalized_shared"]["output"]
            replies[task] = member
            require(
                row["arms"]["normalized_shared"]["stopped"], "Scope reply did not stop"
            )
            require(
                row["target"] == member
                and archive.read(member)
                == (folder / f"uming-{task}-reply.png").read_bytes()
                and archive.read(row["input"])
                == (folder / f"uming-{task}-request.png").read_bytes(),
                "Linked scope exemplar differs",
            )
    return dict(
        result=file_hash(folder / "result.json"),
        scores=file_hash(folder / "scores.json"),
        archive=actual["images_sha256"],
        audit=file_hash(failure_path),
        failure_counts=pooled["normalized_shared"]["stages"],
        uming_replies=replies,
        promote=actual["promote"],
        conditions=actual["conditions"],
    )


def choice_material():
    fit = read(CHOICE / "fit.json")
    freeze = read(CHOICE / "source_freeze.json")
    lang = read(CHOICE / "language.json")
    for mapping in (
        fit["files"],
        freeze["files"],
        lang["bindings"],
        read(CHOICE / "frozen_reviews.json")["files"],
    ):
        for path, digest in mapping.items():
            require(
                file_hash(CHOICE / path) == digest, "Release binding differs: " + path
            )
    predictions = read(CHOICE / "predictions.json")
    rows = read(CHOICE / "emissions.json")
    require(
        len(rows) == fit["held"] == freeze["held"]
        and len({r["id"] for r in rows}) == 256,
        "Held cohort differs",
    )
    totals = {a: Counter() for a in ARMS}
    originals = {}
    blobs = []
    with ZipFile(CHOICE / "answers.zip") as answers, ZipFile(
        CHOICE / "references.zip"
    ) as refs:
        for row, pred in zip(rows, predictions["held"], strict=True):
            require(
                row["id"] == pred["id"] and row["source"] == pred["source"],
                "Source freeze differs",
            )
            png(answers, row["source"])
            target = clauses(refs, row["reference_image"])
            for arm in ARMS:
                ent = row["arms"][arm]
                require(
                    ent["image"] == pred["arms"][arm]["image"],
                    "Answer changed after source freeze",
                )
                groups = clauses(answers, ent["image"])
                a = groups[0] == target[0]
                b = len(groups) == 2 and groups[1] == target[1]
                totals[arm].update(
                    first=a, second=b, joint=a and b, single_group=len(groups) == 1
                )
        require(totals == fit["exact"], "Exact matches to reference differ")
    reviews = [{r["id"]: r for r in read(CHOICE / f"review_{j}.json")} for j in "AB"]
    grades = {a: Counter() for a in ARMS}
    contrasts = {a: Counter() for a in ARMS[1:]}
    first = {}
    written = None
    edited = 0
    for row in rows[: lang["held"]]:
        joint = {}
        for arm in ARMS:
            ident = row["arms"][arm]["id"]
            g, m = (all(v[ident][k] for v in reviews) for k in METRICS[:2])
            joint[arm] = g and m
            grades[arm].update(grammar=g, meaning=m, complete=g and m)
        changed = row["source"] != row["arms"]["choice"]["image"]
        edited += joint["choice"] and changed
        for arm in ARMS[1:]:
            pair = (joint["choice"], joint[arm])
            label = {
                (True, True): "both",
                (True, False): "gain",
                (False, True): "loss",
                (False, False): "neither",
            }[pair]
            contrasts[arm][label] += 1
            if arm == "boundary" and label in ("gain", "loss"):
                first.setdefault(label, row)
                if label == "gain" and changed and written is None:
                    written = row
    require(
        grades == lang["totals"]
        and all(contrasts[a] == lang["paired"][a]["complete"] for a in contrasts),
        "Paired consensus differs",
    )
    consensus = {
        m: sum(reviews[0][i][m] == reviews[1][i][m] for i in reviews[0])
        for m in METRICS[:2]
    }
    criteria = dict(
        complete=grades["choice"]["complete"] >= grades["boundary"]["complete"] + 4,
        fidelity=grades["choice"]["meaning"] >= grades["boundary"]["meaning"],
        gained_over_disabled=contrasts["no_bank"]["gain"] >= 1,
    )
    require(
        len(reviews[0]) == len(reviews[1]) == lang["distinct"]
        and consensus == lang["agreement"]
        and criteria == lang["conditions"],
        "Reader agreement or adoption criteria differ",
    )
    for k, r in first.items():
        require(
            lang["first"]["boundary"][k]["case"] == r["id"], "Wrong boundary specimen"
        )
    require(
        written is not None and lang["advance"] == all(lang["conditions"].values()),
        "Edited specimen or decision differs",
    )
    table = [["Writer", "First", "Second", "Both", "Grammar", "Faithful", "Both"]]
    for arm, name in zip(
        ARMS,
        ["Opening choice", "Bank disabled", "Prior splice", "Boundary"],
        strict=True,
    ):
        table.append(
            [
                name,
                *[str(totals[arm][k]) for k in ("first", "second", "joint")],
                *[str(grades[arm][k]) for k in METRICS],
            ]
        )
    labels = [
        [
            "a   Matching a reference and conveying both events",
            4,
            0,
            646,
            22,
            17,
            "head",
        ],
        ["Exact clauses  ·  256 sources", 168, 28, 220, 18, 13, "axis"],
        ["Both readers  ·  first 32 sources", 376, 28, 266, 18, 13, "axis"],
    ]
    rec = dict(
        file="Choosing_a_source_or_stored_clause_opening",
        table=table,
        details=[],
        linked=originals,
        fit=file_hash(CHOICE / "fit.json"),
        language=file_hash(CHOICE / "language.json"),
        freeze=file_hash(CHOICE / "source_freeze.json"),
        original_outputs=fit["files"]["answers.zip"],
        edited_complete=edited,
        conditions=lang["conditions"],
        first={k: v["id"] for k, v in first.items()},
        first_written=written["id"],
        notes="The first gain and first loss versus the WikiSplit boundary comparator are fixed by release order among both-reader complete judgments. Both choice outputs equal their sources. The first edited gain also appears. All complete original PNGs are linked from the article. Source: Wikipedia contributors via WikiSplit (Botha et al.), CC BY-SA 4.0. Frozen fit, images and reviews: references/evidence/opening_choice/.",
    )
    bands = fit["band"]["arms"]
    require(
        bands["choice"]["image"]
        == bands["boundary"]["image"]
        == predictions["band"]["arms"]["choice"]["image"],
        "Band opening differs",
    )
    with ZipFile(CHOICE / "answers.zip") as z:
        for case, row, y, title in [
            (
                "first_gain",
                first["gain"],
                176,
                "b   First gain over the boundary writer",
            ),
            ("first_loss", first["loss"], 264, "c   First loss to the boundary writer"),
            (
                "first_written_gain",
                written,
                401,
                "d   First gain with a newly written split",
            ),
        ]:
            labels.append(
                [
                    title + "  ·  source " + row["id"].split("/")[-1],
                    4,
                    y,
                    647,
                    22,
                    17,
                    "head",
                ]
            )
            same = row["arms"]["choice"]["image"] == row["source"]
            require(same == (case != "first_written_gain"), "Specimen identity differs")
            imgs = [
                ("source", row["source"]),
                ("choice", row["arms"]["choice"]["image"]),
                ("boundary", row["arms"]["boundary"]["image"]),
            ]
            for name, key in imgs:
                originals[case + "/" + name + ".png"] = key + ".png"
                if case == "first_written_gain":
                    require(
                        file_hash(CHOICE / ("first-written-gain-" + name + ".png"))
                        == key,
                        "Published edit differs",
                    )
            if case == "first_gain":
                layout = [
                    ("Source = choice", imgs[0][1], y + 24, 19),
                    ("Boundary", imgs[2][1], y + 47, 34),
                ]
            elif case == "first_loss":
                layout = [
                    ("Source = choice", imgs[0][1], y + 24, 44),
                    ("Boundary", imgs[2][1], y + 72, 59),
                ]
            else:
                layout = [
                    ("Source", imgs[0][1], y + 24, 35),
                    ("Choice", imgs[1][1], y + 63, 48),
                    ("Boundary", imgs[2][1], y + 115, 48),
                ]
            for name, key, top, height in layout:
                put_image(
                    rec, blobs, z, key + ".png", case, name, (108, top, 545, height)
                )
                labels.append([name, 4, top + (height - 15) / 2, 101, 17, 12, "axis"])
        originals["band/source.png"] = fit["band"]["source"] + ".png"
        for a in ARMS:
            originals["band/" + a + ".png"] = bands[a]["image"] + ".png"
    labels.append(
        [
            "Wikipedia contributors · WikiSplit (CC BY-SA 4.0)",
            4,
            570,
            650,
            18,
            11,
            "note",
        ]
    )
    rec["layout"] = dict(
        width=656,
        height=590,
        labels=labels,
        table=dict(
            x=4, y=49, columns=[162, 70, 70, 70, 87, 87, 95], height=102, size=13
        ),
    )
    return rec, blobs


def publish(study, build=False):
    material, source = (
        (history_material, HISTORY) if study == "history" else (choice_material, CHOICE)
    )
    r, blobs = material()
    receipt = EV / (source.name + "_article_figure.json")
    folder = EV / (source.name + "_examples")
    options = dict(
        columns=r["layout"]["table"]["columns"],
        left=r["layout"]["table"]["x"],
        numeric_y=(36, 111) if study == "history" else (34, 128),
    )

    def checked(directory):
        return check(directory, r, blobs, **options)

    if build:
        with TemporaryDirectory(prefix="ilm-native-plate-") as tmp:
            stage = Path(tmp)
            export(stage, r, blobs, Path(__file__).with_suffix(".mjs"))
            r["outputs"] = checked(stage)
            for ext in EXTENSIONS:
                shutil.copyfile(stage / (r["file"] + ext), FIG / (r["file"] + ext))
    else:
        r["outputs"] = checked(FIG)
    archive = "images.zip" if study == "history" else "answers.zip"
    with ZipFile(source / archive) as z:
        for name, member in r["linked"].items():
            target = folder / name
            if build:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
            require(file_hash(target) + ".png" == member, "Linked full image differs")
    if build:
        receipt.write_text(json.dumps(r, indent=2) + "\n")
    else:
        require(read(receipt) == r, "Figure receipt differs")
    return r, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["history", "choice"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    publish(args.study, not args.verify)
