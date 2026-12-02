"""Build or verify the manuscript figure from the joined span-choice result."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageChops
from scipy.stats import binomtest

from scripts.figure_natural_reasons import tighten
from scripts.figure_paired_word_binding import check_exports, raw_png
from scripts.figure_visual_boundary_origins import render
from scripts.figure_word_derivation import read, require, sha

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path("references/evidence/reviewed_span_choice")
PAPER = Path("publication/ilm-nature")
NAME = "Choosing_between_pictured_sentence_splits"
RECEIPT = PAPER / "evidence/reviewed_span_choice_figure.json"
CATEGORIES = ["Two grammatical sentences", "Meaning preserved", "Both criteria"]
ARMS = {"parent": "Rule support", "reviewed": "Learned choice"}
EXTENSIONS = (".pptx", ".pdf", ".png")


def compact_rows(blob):
    """Preserve every glyph at native resolution and preserve each row boundary."""
    lines = []
    with Image.open(BytesIO(blob)) as page:
        require(page.mode == "L" and not (page.height % 32 or page.width % 32),
                "Unexpected pictured cell layout")
        for top in range(0, page.height, 32):
            row = page.crop((0, top, page.width, top + 32))
            if row.getextrema()[0] == 255:
                lines.append(Image.new("L", (1, 10), 255))
            else:
                with Image.open(BytesIO(tighten(raw_png(row)))) as tight:
                    box = ImageChops.invert(tight).getbbox()
                    lines.append(tight.crop((0, box[1], tight.width, box[3])))
    canvas = Image.new("L", (max(im.width for im in lines),
                             sum(im.height for im in lines) + 3 * (len(lines) - 1)), 255)
    top = 0
    for line in lines:
        canvas.paste(line, (0, top))
        top += line.height + 3
    return canvas


def evidence(root):
    folder = root / EVIDENCE
    # The joined result is the sole admission point, including for figure verification.
    joined = read(folder / "result.json")
    fit_blob = (folder / "fit.json").read_bytes()
    require(sha(fit_blob) == joined["fit"], "Joined result does not authenticate the fit")
    fit = json.loads(fit_blob)
    for name in ("held_emissions.json", "answers.zip"):
        require(sha((folder / name).read_bytes()) == fit["files"][name],
                f"Fit does not authenticate {name}")
    rows = read(folder / "held_emissions.json")
    ids = [row["family"] for row in rows]
    n = joined["families"]
    require(ids == sorted(set(ids)) and len(ids) == n == fit["held"] == 32,
            "Expected all 32 distinct sources in release order")
    changed = [r for r in rows if r["arms"]["parent"]["answer"] != r["arms"]["reviewed"]["answer"]]
    require(len(changed) == joined["changed"] == fit["changed"], "Changed image count differs")
    require(dict(Counter(str(len(r["candidates"])) for r in rows)) == fit["candidate_count"],
            "Candidate multiplicities differ")
    example = (changed or rows)[0]
    n_both, gain, loss, neither = [joined["paired"].get(k, 0) for k in ("both", "gain", "loss", "neither")]
    require(n == n_both + gain + loss + neither and gain + loss <= len(changed), "Invalid pairing")
    axes = joined["outcomes"]
    series = {label: [axes[arm][k] for k in ("grammar", "meaning", "complete")]
              for arm, label in ARMS.items()}
    for arm, count in (("parent", n_both + loss), ("reviewed", n_both + gain)):
        require(0 <= count == axes[arm]["complete"] <= min(axes[arm]["grammar"], axes[arm]["meaning"])
                and max(axes[arm]["grammar"], axes[arm]["meaning"]) <= n, "Invalid joint success count")
    p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
    extend = gain - loss >= 4 and axes["reviewed"]["meaning"] >= axes["parent"]["meaning"]
    require(p == joined["two_sided_sign_p"] and extend == joined["extend"], "Decision differs")

    fields = [("Pictured source", example["source"])]
    if changed:
        fields += [(label, example["arms"][arm]["answer"]) for arm, label in ARMS.items()]
    else:
        fields.append(("Both writers", example["arms"]["parent"]["answer"]))
    with ZipFile(folder / "answers.zip") as archive:
        views = []
        for label, key in fields:
            original = archive.read(key + ".png")
            require(sha(original) == key, "Archive member contradicts emission record")
            views.append((label, key, compact_rows(original)))

    # Use a common magnification for the paired answers and allow room for their labels.
    scale = min(1.0, 614 / max(im.width for _, _, im in views),
                (280 - 25 * len(views)) / sum(im.height for _, _, im in views))
    details, blobs = [], []
    top = 249
    for label, key, im in views:
        display = raw_png(im)
        details.append(dict(label=label, member=key + ".png", display_sha256=sha(display),
                            label_y=top, box_css=[25, top + 20, im.width * scale, im.height * scale]))
        blobs.append(display)
        top += 25 + im.height * scale
    record = dict(file=NAME, result=sha((folder / "result.json").read_bytes()), fit=joined["fit"],
                  archive=fit["files"]["answers.zip"], emissions=fit["files"]["held_emissions.json"],
                  family=example["family"], ordinal=ids.index(example["family"]) + 1,
                  changed=len(changed), families=n, categories=CATEGORIES, series=series,
                  paired=dict(both=n_both, gain=gain, loss=loss, neither=neither),
                  details=details)
    return record, blobs


def check(folder, record, blobs):
    check_exports(folder, record["series"], record["details"], blobs,
                  name=NAME, categories=CATEGORIES, tick=32)
    return {ext: sha((folder / (NAME + ext)).read_bytes()) for ext in EXTENSIONS}


def verify_figure(root=ROOT):
    record, blobs = evidence(root)
    record["outputs"] = check(root / PAPER / "figures", record, blobs)
    require(record == read(root / RECEIPT), "Figure provenance differs from the frozen evidence")
    return record, blobs


def verify_choice_companions(root=ROOT):
    """Recount the joined 12-source ceiling and the companion's training preferences."""
    folder = root / EVIDENCE
    audit = read(folder / "repertoire_result.json")
    prep = read(folder / "repertoire.json")
    require(sha((folder / "repertoire.json").read_bytes()) == audit["repertoire"]
            and sha((folder / "fit.json").read_bytes()) == prep["primary"],
            "Repertoire audit belongs to a different fit")
    n = audit["families"]
    rows = read(folder / "held_emissions.json")[:n]
    require(n == prep["families"] == 12, "Unexpected audit panel")
    totals = Counter()
    n_candidates = 0
    for row, case in zip(rows, audit["cases"], strict=True):
        good = case["good"]
        require(case["family"] == row["family"] and len(good) == len(row["candidates"]),
                "Audit does not enumerate the first twelve sources")
        parent, chosen = good[0], good[row["selected"]]
        require((parent, chosen) == (case["parent"], case["chosen"]), "Audit choice differs")
        totals.update(ceiling=any(good), parent=parent, reviewed=chosen,
                      selection_loss=any(good) and not chosen, repertoire_loss=not any(good),
                      accepted_candidates=sum(good))
        n_candidates += len(good)
    require(totals == audit["totals"] and n_candidates == prep["candidates"],
            "Joined repertoire counts differ")
    companion = root / "datasets/visual_split_alternatives/reviewed_axes.jsonl"
    training = [json.loads(line) for line in companion.read_bytes().splitlines()]
    strict = [r for r in training if len(r["accepted"]) == 1]
    writable = sum(r["reachable"][r["accepted"][0]] for r in strict)
    return dict(repertoire_result=sha((folder / "repertoire_result.json").read_bytes()),
                families=n, candidates=n_candidates, totals=dict(totals),
                training_companion=sha(companion.read_bytes()), training_families=len(training),
                strictly_preferred=len(strict), writable_preferred=writable)


def build():
    record, blobs = evidence(ROOT)
    with TemporaryDirectory(prefix="ilm-span-choice-figure-") as tmp:
        stage = Path(tmp)
        for i, blob in enumerate(blobs):
            (stage / f"{i}.png").write_bytes(blob)
        (stage / "comparison.json").write_text(json.dumps(record))
        render(stage, record["details"], record["series"], name=NAME,
               slide=Path(__file__).with_suffix(".mjs").read_text(), categories=CATEGORIES,
               title="Choosing between pictured sentence splits",
               subject="Paired English grammaticality and source fidelity")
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
    print(f"Verified family {record['family']} and {record['families']} paired choices.")
