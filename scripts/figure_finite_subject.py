"""Build and audit the free-choice plate from the joined finite-clause study."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json

from PIL import Image

from scripts.figure_paired_word_binding import check_exports, raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, PAPER, ROOT, compact_rows
from scripts.figure_visual_boundary_origins import render
from scripts.figure_word_derivation import read, require, sha

FOLDER = Path("references/evidence/finite_subject_writer")
RECEIPT = PAPER / "evidence/finite_subject_figure.json"
NAME = "Subjects_and_finite_predicates_in_pictured_replies"
ARMS = {"parent": "Rule support", "reviewed": "Reviewed choice",
        "pooled": "Order-free", "ordered": "Ordered"}
AXES = {"grammar": "Two grammatical sentences", "meaning": "Meaning preserved",
        "complete": "Both criteria"}


def authenticated(path, expected):
    blob = path.read_bytes()
    require(sha(blob) == expected, f"Evidence binding differs for {path}")
    return blob


def example(rows, credits):
    for other in ("reviewed", "pooled", "parent"):
        for criterion in ("complete", "image"):
            for row in rows:
                a, b = (row["arms"][arm] for arm in (other, "ordered"))
                if criterion == "complete":
                    different = credits[a["id"]]["complete"] != credits[b["id"]]["complete"]
                else:
                    different = a["image"] != b["image"]
                if different:
                    return row, other, criterion
    return rows[0], "reviewed", "shared"


def second_sentence(blob):
    with Image.open(BytesIO(blob)) as im:
        empty = [y for y in range(0, im.height, 32)
                 if im.crop((0, y, im.width, y + 32)).getextrema()[0] == 255]
        require(len(empty) == 1 and 0 < empty[0] < im.height - 32, "Expected two sentence blocks")
        split = empty[0]
        first = compact_rows(raw_png(im.crop((0, 0, im.width, split))))
        box = (0, split + 32, im.width, im.height)
        return raw_png(first), compact_rows(raw_png(im.crop(box))), list(box)


def evidence(root):
    folder = root / FOLDER
    # A fit or an incomplete panel cannot admit this figure.
    joined = read(folder / "result.json")
    fit = json.loads(authenticated(folder / "fit.json", joined["fit"]))
    frozen = json.loads(authenticated(folder / "frozen.json", joined["frozen"]))
    require(set(frozen) == {"reader_A.json", "reader_B.json"}, "Expected two frozen readers")
    rows = json.loads(authenticated(folder / "emissions.json", fit["files"]["emissions.json"]))
    roster = json.loads(authenticated(folder / "held_sources.json", fit["roster"]))
    ids = [r["family"] for r in rows]
    require(ids == sorted(set(ids)) == [r["family"] for r in roster["sources"]]
            and len(ids) == joined["held"] == fit["held"] == 32, "Wrong held panel or order")
    arm_ids = {r["arms"][a]["id"] for r in rows for a in ARMS}
    judges = []
    for filename, digest in frozen.items():
        assessments = json.loads(authenticated(folder / filename, digest))
        votes = {r["id"]: r for r in assessments}
        require(len(assessments) == len(arm_ids) == fit["masked"] and votes.keys() == arm_ids,
                "Frozen assessments differ from the output panel")
        require(all(type(r[axis]) is bool for r in assessments for axis in ("grammar", "meaning")),
                "Expected Boolean grades")
        judges.append(votes)
    credits = {}
    for identifier in arm_ids:
        scores = {axis: all(j[identifier][axis] for j in judges) for axis in ("grammar", "meaning")}
        credits[identifier] = {**scores, "complete": all(scores.values())}

    counts = {arm: {axis: sum(credits[r["arms"][arm]["id"]][axis] for r in rows)
                    for axis in AXES} for arm in ARMS}
    require(counts == joined["counts"], "Consensus counts differ")
    paired = {}
    labels = {(True, True): "both", (False, True): "gain",
              (True, False): "loss", (False, False): "neither"}
    for other in ("parent", "reviewed", "pooled"):
        pairs = [tuple(credits[r["arms"][a]["id"]]["complete"] for a in (other, "ordered"))
                 for r in rows]
        paired[other] = dict(Counter(labels[p] for p in pairs))
    require(paired == joined["paired"], "Paired complete gains and losses differ")
    ordered = counts["ordered"]
    extend = (ordered["complete"] >= counts["reviewed"]["complete"] + 4
              and ordered["complete"] >= counts["pooled"]["complete"] + 2
              and ordered["meaning"] >= counts["reviewed"]["meaning"])
    require(extend == joined["extend"], "Decision differs from the registered criteria")

    row, other, criterion = example(rows, credits)
    arms = row["arms"]
    require(other == "reviewed" and criterion == "complete"
            and credits[arms["ordered"]["id"]]["complete"]
            and paired[other].get("loss") == 1,
            "Gain and sole-loss labels do not describe the selected comparison")
    members = [("Pictured source", row["source"])]
    for key in dict.fromkeys(arms[a]["image"] for a in (other, "ordered")):
        owners = [a for a in ARMS if arms[a]["image"] == key]
        outcomes = [credits[arms[a]["id"]] for a in owners]
        require(all(o == outcomes[0] for o in outcomes), "Identical replies have different grades")
        members.append((" / ".join(ARMS[a] for a in owners), key))
    archive = folder / "answers.zip"
    authenticated(archive, fit["files"][archive.name])
    loss = next(r for r in rows if credits[r["arms"]["reviewed"]["id"]]["complete"]
                and not credits[r["arms"]["ordered"]["id"]]["complete"])
    with ZipFile(archive) as z:
        views = []
        for label, key in members:
            blob = z.read(key + ".png")
            require(sha(blob) == key, "Image disagrees with the emission record")
            views.append((label, key, compact_rows(blob), None))
        first_sentences = []
        for arm in ("reviewed", "ordered"):
            key = loss["arms"][arm]["image"]
            blob = z.read(key + ".png")
            require(sha(blob) == key, "Loss specimen disagrees with emission record")
            first, second, crop = second_sentence(blob)
            first_sentences.append(first)
            label = " / ".join(ARMS[a] for a in ARMS if loss["arms"][a]["image"] == key)
            views.append((label, key, second, crop))
        require(first_sentences[0] == first_sentences[1], "First sentences of the loss differ")

    scale = min(1, 620 / max(im.width for _, _, im, _ in views),
                (317 - 21 * len(views) - 24) / sum(im.height for _, _, im, _ in views))
    details, blobs = [], []
    top = 218
    for label, key, im, crop in views:
        if len(details) == len(members):
            loss_heading_y = top
            top += 24
        blob = raw_png(im)
        details.append(dict(label=label, member=key + ".png", display_sha256=sha(blob),
                            crop=crop, label_y=top, box_css=[21, top + 16, im.width * scale, im.height * scale]))
        top += 21 + im.height * scale
        blobs.append(blob)
    record = dict(file=NAME, result=sha((folder / "result.json").read_bytes()), fit=joined["fit"],
                  frozen=joined["frozen"], roster=fit["roster"], emissions=fit["files"]["emissions.json"],
                  archive=fit["files"]["answers.zip"], families=len(rows), masked=len(arm_ids),
                  categories=list(ARMS.values()),
                  series={label: [counts[a][k] for a in ARMS] for k, label in AXES.items()},
                  paired=paired, extend=extend, family=row["family"], ordinal=ids.index(row["family"]) + 1,
                  comparison=other, criterion=criterion,
                  loss_family=loss["family"], loss_ordinal=ids.index(loss["family"]) + 1,
                  loss_heading_y=loss_heading_y, full_images=len(members),
                  example_scores={arm: credits[choice["id"]] for arm, choice in arms.items()},
                  details=details)
    return record, blobs


def check(folder, record, blobs):
    check_exports(folder, record["series"], record["details"], blobs,
                  name=NAME, categories=record["categories"], tick=32)
    return {ext: sha((folder / (NAME + ext)).read_bytes()) for ext in EXTENSIONS}


def verify_figure(root=ROOT):
    record, blobs = evidence(root)
    record["outputs"] = check(root / PAPER / "figures", record, blobs)
    require(record == read(root / RECEIPT), "Figure receipt differs")
    return record, blobs


def build():
    record, blobs = evidence(ROOT)
    with TemporaryDirectory(prefix="ilm-finite-figure-") as tmp:
        stage = Path(tmp)
        for i, blob in enumerate(blobs):
            (stage / f"{i}.png").write_bytes(blob)
        (stage / "comparison.json").write_text(json.dumps(record))
        render(stage, record["details"], record["series"], name=NAME,
               slide=Path(__file__).with_suffix(".mjs").read_text(), categories=record["categories"],
               title="Subjects and finite predicates in pictured replies",
               subject="Free choice of two-sentence answers on 32 further Wikipedia passages")
        record["outputs"] = check(stage, record, blobs)
        for ext in EXTENSIONS:
            copyfile(stage / (NAME + ext), ROOT / PAPER / "figures" / (NAME + ext))
        (ROOT / RECEIPT).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if not parser.parse_args().verify:
        build()
    record, _ = verify_figure()
    print(f"Verified {record['families']} source families and example {record['family']}.")
