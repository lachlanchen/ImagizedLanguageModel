"""Build and verify the two-clause span grammar plate from the published pixel archive."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.natural_reason import read_runs
from scripts.figure_natural_reasons import tighten
from scripts.figure_paired_word_binding import strip, check_exports, raw_png
from scripts.figure_visual_boundary_origins import render
from scripts.figure_word_derivation import read, require, sha

ROOT = Path(__file__).resolve().parents[1]
EV = Path("references/evidence/visual_span_grammar")
PAPER = Path("publication/ilm-nature")
NAME = "Writing_two_clauses_with_pictured_spans"
EXT = (".pdf", ".png", ".pptx")
CATEGORIES = ["Literal reader", "Fixed widths", "Flexible widths"]
ARMS = ("reader", "fixed", "flexible")


SPEC = Path("references/evidence/visual_span_specimen")
DICT = Path("references/evidence/span_dictionary_transfer/result.json")
SUPPORT = [
    SPEC / "result.json",
    SPEC / "examples.zip",
    EV / "english_review/result.json",
    DICT,
    EV / "formal.json",
]


def companion_hashes(root):
    return {str(p): sha((root / p).read_bytes()) for p in SUPPORT}


def historical_rows(root, details, blobs):
    study = read(root / SPEC / "result.json")
    archive = SPEC / "examples.zip"
    require(
        sha((root / archive).read_bytes()) == study["examples_sha256"],
        "Historical archive differs",
    )
    require(
        study["parent_result_sha256"] == sha((root / EV / "result.json").read_bytes()),
        "Wrong English fit",
    )
    counts = study["counts"]["flexible"]
    require(
        all(
            (counts[p]["both_exact"], counts[p]["both_bound"]) == (41, 177)
            for p in study["presentations"]
        )
        and (
            counts["historical"]["both_agree_given_english_rules"],
            counts["historical"]["english_both_rules"],
        )
        == (231, 232),
        "Changed historical transfer counts",
    )
    with ZipFile(root / archive) as z:
        for tag, case_id, row, word, label, y in (
            ("first_both_exact_with_rules", 32779, 0, 0, "Brisbane reply", 486),
            ("first_failure", 32768, 2, 1, "Typewriter reply", 512),
        ):
            require(study["selected"][tag] == case_id, "Historical example differs")
            case = next(c for c in study["cases"] if c["id"] == case_id)
            member = f"{tag}/{case_id}/historical/original/flexible.png"
            blob = z.read(member)
            key = case["presentations"]["historical"][0]["arms"]["flexible"]["answer"]
            require(sha(blob) == key, "Historical reply hash differs")
            with Image.open(BytesIO(blob)) as im:
                require(
                    im.height == 96
                    and im.crop((0, 32, im.width, 64)).getextrema() == (255, 255),
                    "Clause layout differs",
                )
                box = [0, 32 * row, im.width, 32 * (row + 1)]
                line = im.crop(box)
                shape = study["specimens"][word]["historical_ink_sha256"]
                require(
                    [sha(w) for w in read_runs(line)[0]].count(shape) == 1,
                    "Historical word ink differs",
                )
                clip = tighten(raw_png(line))
            with Image.open(BytesIO(clip)) as im:
                w, h = im.size
            scale = min(0.75, 506 / w)
            details.append(
                dict(
                    case=case_id,
                    side=0,
                    field="answer",
                    member=member,
                    archive=str(archive),
                    original_sha256=key,
                    original=str(EV / "figure_ink" / f"strip-{len(details):02d}.png"),
                    box_xyxy=box,
                    readback=(
                        "He was [oracle-bone specimen] at Brisbane Grammar School ."
                        if word == 0
                        else "[oracle-bone specimen] been reinvented in various forms throughout the 1800s ."
                    ),
                    display_sha256=sha(clip),
                    label=label,
                    center_y=y,
                    box_css=[137, y - h * scale / 2, w * scale, h * scale],
                )
            )
            blobs.append(clip)


def material(root):
    result = read(root / EV / "result.json")
    cases = result["cases"]
    require([c["id"] for c in cases] == list(range(32768, 33024)), "Wrong family order")
    require(not any(c["overlaps_fit"] for c in cases), "Fit overlap")
    archive = root / EV / "outputs.zip"
    require(
        sha(archive.read_bytes()) == result["archive_sha256"], "Changed pixel archive"
    )
    series = {"Both complete replies exact": [], "Clause binding on both versions": []}
    exact = {}
    with ZipFile(archive) as z:
        used = set()
        for arm in ARMS:
            successes, bound = [], 0
            for c in cases:
                require(len(c["views"]) == 2, "Unpaired family")
                hits = []
                for v in c["views"]:
                    out = v["arms"][arm]
                    used.update((v["source"], v["target"], out["answer"]))
                    hit = out["answer"] == v["target"]
                    require(
                        hit == out["exact"], "Pixel identity differs from exact grade"
                    )
                    hits.append(hit)
                if all(hits):
                    successes.append(c["id"])
                bound += all(v["arms"][arm]["bound"] for v in c["views"])
            totals = result["summary"]["arms"][arm]["all"]
            require(
                (len(successes), bound) == (totals["both_exact"], totals["both_bound"]),
                "Count drift",
            )
            series["Both complete replies exact"].append(len(successes))
            series["Clause binding on both versions"].append(bound)
            exact[arm] = set(successes)
        require(
            {key + ".png" for key in used} == set(z.namelist())
            and all(sha(z.read(key + ".png")) == key for key in used),
            "PNG inventory differs",
        )
        gains = len(exact["flexible"] - exact["fixed"])
        losses = len(exact["fixed"] - exact["flexible"])
        require(
            (gains, losses)
            == (
                result["summary"]["complete_gains"],
                result["summary"]["complete_losses"],
            )
            == (26, 4),
            "Gains/losses differ",
        )
        good, bad = [
            next(c for c in cases if (c["id"] in exact["flexible"]) == hit)
            for hit in (True, False)
        ]
        require((good["id"], bad["id"]) == (32779, 32768), "Selected cases differ")
        details, blobs = [], []

        def add(case, side, field, row, words, entire_row, label, y):
            view = case["views"][side]
            key = (
                view["arms"]["flexible"]["answer"] if field == "answer" else view[field]
            )
            member = key + ".png"
            full = z.read(member)
            box, clip = strip(full, row, words, entire_row)
            with Image.open(BytesIO(clip)) as im:
                w, h = im.size
            scale = min(0.79, 506 / w)
            d = dict(
                case=case["id"],
                side=side,
                field=field,
                member=member,
                archive=str(EV / "outputs.zip"),
                original_sha256=key,
                original=str(EV / "figure_ink" / f"strip-{len(details):02d}.png"),
                box_xyxy=box,
                readback=words,
                display_sha256=sha(clip),
                label=label,
                center_y=y,
                box_css=[137, y - h * scale / 2, w * scale, h * scale],
            )
            details.append(d)
            blobs.append(clip)

        for side, base in ((0, 234), (1, 303)):
            a, b = (("educated", "became"), ("became", "educated"))[side]
            view = good["views"][side]
            with Image.open(BytesIO(z.read(view["target"] + ".png"))) as im:
                require(
                    im.height == 96
                    and im.crop((0, 32, im.width, 64)).getextrema() == (255, 255),
                    "Reference clause break differs",
                )
            add(
                good,
                side,
                "source",
                0,
                f"He was {a} at Brisbane Grammar School and {b} an articled clerk .",
                True,
                ("Original source", "Exchanged source")[side],
                base,
            )
            add(
                good,
                side,
                "answer",
                0,
                f"He was {a} at Brisbane Grammar School .",
                True,
                "Reply, clause 1",
                base + 21,
            )
            add(
                good,
                side,
                "answer",
                2,
                f"He was {b} an articled clerk .",
                True,
                "Reply, clause 2",
                base + 42,
            )
        add(
            bad,
            0,
            "source",
            1,
            "Mill and have been reinvented in various forms throughout the 1800s .",
            True,
            "End of source",
            389,
        )
        add(
            bad,
            0,
            "answer",
            3,
            "have been reinvented in various forms throughout the 1800s .",
            True,
            "Reply, clause 2",
            411,
        )
        add(
            bad,
            0,
            "target",
            3,
            "Typewriters with various keyboards had been have been reinvented",
            False,
            "Reference opening",
            433,
        )
    historical_rows(root, details, blobs)
    return series, details, blobs


def verify_figure(root=ROOT):
    root = Path(root)
    series, ds, bs = material(root)
    folder = root / PAPER / "figures"
    receipt = read(root / EV / "figure.json")
    require(
        receipt["result"] == sha((root / EV / "result.json").read_bytes())
        and receipt["archive"] == sha((root / EV / "outputs.zip").read_bytes()),
        "Source hashes differ",
    )
    require(
        receipt["companion_sources"] == companion_hashes(root)
        and receipt["file"] == NAME
        and receipt["categories"] == CATEGORIES
        and receipt["series"] == series
        and receipt["details"] == ds
        and receipt["items"]
        == [dict(original=d["original"], sha256=d["display_sha256"]) for d in ds],
        "Figure receipt differs",
    )
    for d, b in zip(ds, bs, strict=True):
        require((root / d["original"]).read_bytes() == b, "Saved strip differs")
    require(
        receipt["outputs"] == {e: sha((folder / (NAME + e)).read_bytes()) for e in EXT},
        "Changed figure file",
    )
    check_exports(folder, series, ds, bs, name=NAME, categories=CATEGORIES, tick=200)
    return dict(instances=len(ds), series=series)


def build():
    series, ds, bs = material(ROOT)
    with TemporaryDirectory(prefix="ilm-span-figure-") as tmp:
        folder = Path(tmp)
        for i, b in enumerate(bs):
            (folder / f"{i}.png").write_bytes(b)
        dims = render(
            folder,
            ds,
            series,
            name=NAME,
            slide=Path(__file__).with_suffix(".mjs").read_text(),
            categories=CATEGORIES,
            title="Writing two clauses with pictured spans",
            subject="Exactly reproducing automatically constructed Wikipedia references",
        )
        check_exports(
            folder, series, ds, bs, name=NAME, categories=CATEGORIES, tick=200
        )
        for d, b in zip(ds, bs, strict=True):
            dest = ROOT / d["original"]
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(b)
        for ext in EXT:
            shutil.copyfile(
                folder / (NAME + ext), ROOT / PAPER / "figures" / (NAME + ext)
            )
        receipt = dict(
            file=NAME,
            result=sha((ROOT / EV / "result.json").read_bytes()),
            archive=sha((ROOT / EV / "outputs.zip").read_bytes()),
            companion_sources=companion_hashes(ROOT),
            categories=CATEGORIES,
            series=series,
            selection="First both-version exact flexible family and first flexible miss in evaluation order.",
            display="Contiguous original PNG rows or row excerpts. Only white spacing between glyphs is tightened.",
            dimensions=dims,
            details=ds,
            items=[
                dict(original=d["original"], sha256=d["display_sha256"]) for d in ds
            ],
            outputs={e: sha((folder / (NAME + e)).read_bytes()) for e in EXT},
        )
        (ROOT / EV / "figure.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return verify_figure()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    print(
        json.dumps(verify_figure() if parser.parse_args().verify else build(), indent=2)
    )
