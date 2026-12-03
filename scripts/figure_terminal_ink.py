"""Make the terminal-mark figure from matched frozen source and output images."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.figure_clause_splice_language import EV, FIG, check, export
from scripts.figure_opening_choice import file_hash
from scripts.figure_optical_event_arguments import word_boxes
from scripts.figure_paired_word_binding import raw_png
from scripts.figure_reviewed_span_choice import EXTENSIONS, ROOT, compact_rows
from scripts.figure_word_derivation import read, require, sha

PUBLIC = ROOT / "references/evidence/discourse_terminal_ink"
EXAMPLES = EV / "terminal_ink_examples"
NAME = "How_the_final_mark_changes_a_free_reply"
RECEIPT = EV / "terminal_ink_article_figure.json"
SELECTION = (("origin/002", "savanna-la-mar", "detached"), ("wiki/1000005", "wikipedia-1000005", "attached"))


def collect(folder):
    result = read(PUBLIC / "result.json")
    require(file_hash(folder / "result.json") == file_hash(PUBLIC / "result.json"), "Private result differs")
    require(file_hash(folder / "pixels.zip") == result["pixels_sha256"] and
            file_hash(folder / "traces.json") == result["traces_sha256"], "Original archives differ")
    cases = {c["case"]: c["versions"] for c in result["cases"]}
    traces = read(folder / "traces.json")
    with ZipFile(folder / "pixels.zip") as z:
        for case, dest, change in SELECTION:
            for version in ("native", change):
                info = cases[case][version]
                trace = traces[case + "/" + info["stored_as"]]
                require((trace["stopped"], trace["steps"]) == (info["stopped"], info["steps"]),
                        "Figure stop record differs")
                for kind in ("source", "answer"):
                    image = z.read(f"{case}/{info['stored_as']}-{kind}.png")
                    require(sha(image) == info[kind + "_sha256"], "Frozen PNG differs")
                    path = EXAMPLES / dest / f"{version}-{kind}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(image)


def material():
    result = read(PUBLIC / "result.json")
    audit = read(PUBLIC / "verification.json")
    panels = result["panels"]
    require(audit["cases"] == audit["native_outputs_reproduced"] == 80 and audit["comparisons"] == 320,
            "Incomplete verification")
    require(audit["result_sha256"] == file_hash(PUBLIC / "result.json"), "Recount refers to a different result")
    for panel in panels:
        require(audit["pixel_and_trace_counts"][panel] == panels[panel]["counts"], "Audited totals differ")
    cases = {c["case"]: c for c in result["cases"]}
    first_loss = next(c["case"] for c in result["cases"] if c["panel"] == "wiki" and
                      c["versions"]["native"]["exact"] and not c["versions"]["attached"]["exact"])
    require(first_loss == SELECTION[1][0], "First exact loss differs")
    for case, dest, change in SELECTION:
        for version in ("native", change):
            for kind in ("source", "answer"):
                path = EXAMPLES / dest / f"{version}-{kind}.png"
                require(file_hash(path) == cases[case]["versions"][version][kind + "_sha256"],
                        "Published example differs")
    rows = [["Outcome", "Pages", "Native", "Closed", "Separate", "Joined"]]
    for label, panel, metric in (
        ("Dictionary, two groups and stop", "dictionary", "two_groups_and_stop"),
        ("Wikipedia, two groups and stop", "wiki", "two_groups_and_stop"),
        ("Wikipedia, exact reply and stop", "wiki", "exact"),
    ):
        counts = panels[panel]["counts"]
        rows.append([label, str(counts["native"]["pages"]),
                     *[str(counts[v][metric]) for v in ("native", "closed", "detached", "attached")]])
    labels = [
        ["a   Changing the final word boundary", 4, 0, 645, 23, 17, "heading"],
        ["b   Savanna-la-Mar  ·  the same passage as in Figure 22", 4, 142, 645, 23, 17, "heading"],
        ["Native input ending", 4, 170, 305, 18, 13, "axis"],
        ["Separate final mark", 326, 170, 320, 18, 13, "axis"],
        ["Both emitted groups with the separate mark", 4, 226, 645, 18, 13, "axis"],
        ["c   Wikipedia  ·  first exact reply lost on joining the mark", 4, 359, 645, 23, 17, "heading"],
        ["Native reply matching the reference", 4, 387, 645, 18, 13, "axis"],
        ["Reply with the joined mark, final two lines", 4, 471, 645, 18, 13, "axis"],
    ]
    details, blobs = [], []
    def place(sample, version, kind, region, left, top):
        case, loc, _ = SELECTION[sample]
        source = (EXAMPLES / loc / f"{version}-{kind}.png").read_bytes()
        with Image.open(BytesIO(source)) as im:
            if region == "ending":
                boxes = word_boxes(im)
                first = boxes[-2] if version == "detached" else boxes[-1]
                require(first[1] == boxes[-1][1], "Terminal word spans two rows")
                rect = [first[0], first[1], boxes[-1][2], boxes[-1][3]]
                crop = im.crop(rect)
                scale = 0.8
            else:
                rect = [0, im.height-64 if region == "tail" else 0, im.width, im.height]
                crop = compact_rows(raw_png(im.crop(rect)))
                scale = min(1, 638/crop.width)
            blob = raw_png(crop)
            width, height = crop.width*scale, crop.height*scale
            details.append(dict(case=case, label=f"{version} {kind}", member=f"{case}/{version}-{kind}.png",
                                original_sha256=sha(source), source_rectangle=rect, original_size=list(im.size),
                                display_sha256=sha(blob), box_css=[left,top,width,height]))
            blobs.append(blob)
    place(0, "native", "source", "ending", 4, 193)
    place(0, "detached", "source", "ending", 326, 193)
    # The entire terminal word is identical apart from the one new blank 32-pixel cell.
    with Image.open(BytesIO(blobs[0])) as joined, Image.open(BytesIO(blobs[1])) as separate:
        boundary = joined.width - 32
        require(separate.size == (joined.width + 32, joined.height) and
                separate.crop((boundary, 0, boundary + 32, 32)).getextrema() == (255, 255) and
                separate.crop((0, 0, boundary, 32)).tobytes() == joined.crop((0, 0, boundary, 32)).tobytes() and
                separate.crop((boundary + 32, 0, separate.width, 32)).tobytes() ==
                joined.crop((boundary, 0, joined.width, 32)).tobytes(), "Terminal source cells differ")
    place(0, "detached", "answer", "whole", 4, 248)
    place(1, "native", "answer", "whole", 4, 409)
    place(1, "attached", "answer", "tail", 4, 493)
    fresh = ROOT / "references/evidence/discourse_fresh_origins"
    fresh_result = read(fresh / "result.json")
    first = read(fresh / "sources.json")["sources"][0]
    row, = [r for r in fresh_result["rows"] if r["row"] == first["row"] and r["arm"] == "detached"]
    require(first["head"] == "Muskoka" and row["structured"] and not row["strict"] and
            not fresh_result["counts"]["detached"]["strict"], "Fresh failure selection differs")
    rec, = [r for r in read(fresh / "packet.json")["records"] if r["id"] == row["id"]]
    with ZipFile(fresh / "review.zip") as review:
        for role, filename in (("page", "source.png"), ("answer", "detached-answer.png")):
            data = (EXAMPLES / "muskoka" / filename).read_bytes()
            require(sha(data) + ".png" == rec[role] and data == review.read(rec[role]),
                    "Muskoka example differs from the masked original")
    with Image.open(BytesIO(data)) as im:
        rect = [0, 96, im.width, im.height]
        require(im.height == 128 and im.crop((0, 64, im.width, 96)).getextrema() == (255, 255)
                and im.crop(rect).getextrema()[0] < 255, "Unexpected second group")
        strip = compact_rows(raw_png(im.crop(rect)))
        display = raw_png(strip)
        scale = min(1, 638 / strip.width)
        details.append(dict(case="Muskoka", label="detached reply, whole second group",
                            member=rec["answer"], masked_id=row["id"], original_sha256=sha(data),
                            source_rectangle=rect, original_size=list(im.size), display_sha256=sha(display),
                            box_css=[4, 566, strip.width*scale, strip.height*scale]))
        blobs.append(display)
    labels.append(["d   Muskoka  ·  second group of the first fresh reply", 4, 537, 645, 23, 17, "heading"])
    table = dict(x=4, y=28, height=100, columns=[259, 65, 67, 69, 90, 91], size=13)
    return dict(file=NAME, result=file_hash(PUBLIC / "result.json"), verification=file_hash(PUBLIC / "verification.json"),
                fresh_result=file_hash(fresh / "result.json"), fresh_archive=file_hash(fresh / "review.zip"),
                archive=result["pixels_sha256"], traces=result["traces_sha256"], details=details, table=rows,
                layout=dict(width=656,height=594,labels=labels,table=table),
                notes="The two source crops share a scale and retain all native spacing. Output ink strips reduce "
                      "only white space. Wiktionary contributors, CC BY-SA 4.0. Wikipedia contributors via "
                      "DiscoFuse, CC BY-SA 3.0."), blobs



def fresh_review():
    folder = ROOT / "references/evidence/discourse_fresh_origins"
    review = read(folder / "result.json")
    freeze = read(folder / "freeze.json")
    require(review["freeze_sha256"] == file_hash(folder / "freeze.json") and
            review["ballot_sha256"] == file_hash(folder / "ballot.json") and
            review["files"] == freeze["files"], "Fresh assessment differs from its seals")
    for filename, expected in freeze["files"].items():
        require(file_hash(folder / filename) == expected, "Frozen panel file differs")
    packet = {r["id"]: r for r in read(folder / "packet.json")["records"]}
    rows = review["rows"]
    require(len(rows) == len(packet) == 3 * review["pages"] == review["replayed"] and
            set(packet) == {r["id"] for r in rows}, "Incomplete fresh assessment")
    with ZipFile(folder / "review.zip") as images:
        for item in packet.values():
            for role in ("page", "question", "answer"):
                member = item[role]
                require(sha(images.read(member)) + ".png" == member, "Masked review image differs")
    for arm, measures in review["counts"].items():
        selected = [r for r in rows if r["arm"] == arm]
        require(len({r["family"] for r in selected}) == len(selected) == review["pages"] and
                all(sum(r[key] for r in selected) == value for key, value in measures.items()),
                "Fresh study denominators or grades differ")
    return dict(result=file_hash(folder / "result.json"), freeze=review["freeze_sha256"],
                ballot=review["ballot_sha256"], families=review["pages"], counts=review["counts"])


def publish(build=False):
    record, blobs = material()
    options = dict(columns=record["layout"]["table"]["columns"], left=4, numeric_y=(33, 100))
    if build:
        with TemporaryDirectory(prefix="ilm-terminal-ink-") as tmp:
            stage = Path(tmp)
            export(stage, record, blobs, Path(__file__).with_name("figure_opening_choice.mjs"))
            record["outputs"] = check(stage, record, blobs, **options)
            for ext in EXTENSIONS:
                copyfile(stage / (NAME + ext), FIG / (NAME + ext))
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record["outputs"] = check(FIG, record, blobs, **options)
        require(record == read(RECEIPT), "Terminal figure receipt differs")
    return record, blobs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Find the selected original images in the frozen archive")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    publish(not args.verify)
