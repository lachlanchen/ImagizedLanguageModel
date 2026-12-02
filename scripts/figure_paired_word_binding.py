"""Build the paired word-binding plate from frozen archived PNGs and per-family scores."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import fitz
import numpy as np
from openpyxl import load_workbook
from PIL import Image

from ilm.visual_lm.natural_reason import read_runs
from scripts.figure_natural_reasons import tighten
from scripts.figure_word_derivation import (
    NS,
    pixels,
    plot_values,
    read,
    require,
    resolve_member,
    sha,
)
from scripts.natural_reason_data import runs

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path("publication/ilm-nature")
EV = Path("references/evidence/paired_word_binding")
COVER = Path("references/evidence/discofuse_optical_training/result.json")
GOOD = Path("references/evidence/standalone_etymology/result.json")
ARCHIVE = EV / "outputs.zip"
GOOD_ZIP = PAPER / "evidence/standalone_etymology.zip"
NAME = "Writing_after_two_source_words_exchange_places"
JS = Path("scripts/figure_paired_word_binding.mjs")
ARMS = ("ordinary", "witnessed")
DIAGNOSIS = Path("references/evidence/conditional_word_witness/result.json")
WRITERS = ("Ordinary writer", "Evidence-supervised writer")
CATEGORIES = [
    "Preference reversed",
    "Rival outranked word",
    "Reached exact prefix",
    "Wrote word there",
]
EXT = (".pdf", ".pptx", ".png")


def raw_png(im):
    stream = BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def strip(blob, row, text, all_words=False, prefix=False):
    """One contiguous rectangle from the named row, checked against the actual ink."""
    pieces = runs(text)
    with Image.open(BytesIO(blob)) as im:
        a = 255 - np.asarray(im.convert("L"))
        cells = a[row * 32 : (row + 1) * 32].reshape(32, -1, 32).transpose(1, 0, 2)
        mask = cells.any(axis=(1, 2))
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        observed = [cells[i:j].tobytes() for i, j in edges]
        if all_words:
            require(observed == pieces, "Incorrect complete answer row")
        starts = [
            i for i in range(len(observed)) if observed[i : i + len(pieces)] == pieces
        ]
        require(len(starts) == 1, "Excerpt changed or ambiguous")
        i = starts[0]
        if prefix:
            require(row == i == 0, "Reply excerpt must start at the first word")
        box = [
            int(edges[i, 0] * 32),
            row * 32,
            int(edges[i + len(pieces) - 1, 1] * 32),
            (row + 1) * 32,
        ]
        return box, tighten(raw_png(im.crop(box)))


def archived_events(blob):
    """Read the word images in order, preserving every blank row as a clause break."""
    with Image.open(BytesIO(blob)) as image:
        rows = read_runs(image)
    return [
        event for row in rows for event in ([sha(word) for word in row] or ["break"])
    ]


def conditional_counts(root, eligible):
    diagnosis = read(root / DIAGNOSIS)
    cases = {case["id"]: case for case in eligible}
    expected = {(family, h, c) for family in cases for h in (0, 1) for c in (0, 1)}
    replays = diagnosis["replay"]
    replay_keys = {(r["family"], r["arm"], r["page"], r["history"]) for r in replays}
    require(
        replay_keys == {(f, arm, h, c) for f, h, c in expected for arm in ARMS}
        and len(replays) == diagnosis["complete_replays"] == 208,
        "Incomplete likelihood replay",
    )
    drift = []
    for r in replays:
        old = cases[r["family"]][r["arm"]]["log_probabilities"][r["page"]][r["history"]]
        require(old == r["previous"], "Original complete-answer score differs")
        drift.append(abs(old - r["reconstructed"]))
    require(
        max(drift) == diagnosis["max_replay_drift_nats"] < 0.002,
        "Replay exceeds tolerance",
    )
    for path in (
        EV / "result.json",
        ARCHIVE,
        Path("references/conditional_word_witness_protocol.md"),
    ):
        require(
            sha((root / path).read_bytes()) == diagnosis["sources"][str(path)],
            "Source differs",
        )

    with ZipFile(root / ARCHIVE) as archive:
        require(
            set(archive.namelist()) == set(diagnosis["images"]),
            "Archive membership differs",
        )
        streams = {}
        for member, digest in diagnosis["images"].items():
            blob = archive.read(member)
            require(sha(blob) == digest, "Probe image differs")
            if member.endswith(("-target.png", "-answer.png")):
                streams[member] = archived_events(blob)

    series = {}
    for arm, label in zip(ARMS, WRITERS, strict=True):
        rows = diagnosis["positions"][arm]
        keys = {(r["family"], r["history"], r["clause"]) for r in rows}
        require(
            keys == expected and len(rows) == 104, "Expected four positions per family"
        )
        counts = [0] * len(CATEGORIES)
        second_reached = 0
        outranked_families = set()
        for r in rows:
            family, h, c = r["family"], r["history"], r["clause"]
            target = streams[f"{family}/{h}-target.png"]
            reply = streams[f"{family}/{arm}/{h}-answer.png"]
            trace = cases[family][arm]["outputs"][h]
            require(
                len(reply) + int(trace["stop"]) == trace["steps"],
                "Free stream length differs",
            )
            witnesses = cases[family]["witnesses"]
            t = r["position"]
            require(
                target[t] == r["gold"] == witnesses[c ^ h]
                and r["foil"] == witnesses[1 ^ c ^ h]
                and target[:t].count("break") == c,
                "Witness or clause differs",
            )
            reached = reply[:t] == target[:t]
            emitted = reached and reply[t : t + 1] == [target[t]]
            reversal = (
                r["gold_log"] > r["foil_log"]
                and r["other_foil_log"] > r["other_gold_log"]
            )
            require(r["rival"] != r["gold"], "Competitor equals expected word")
            outranked = max(r["foil_log"], r["rival_lower_log"]) - r["gold_log"] > 1e-7
            values = [reversal, outranked, reached, emitted]
            require(
                values
                == [
                    r[k] for k in ("source_reversal", "outranked", "reached", "emitted")
                ],
                "Position decision differs from frozen scores or pixels",
            )
            counts = [n + value for n, value in zip(counts, values, strict=True)]
            if outranked:
                outranked_families.add(family)
            second_reached += c == 1 and reached
        total = diagnosis["summary"][arm]["total"]
        require(
            counts
            == [
                total[k]
                for k in (
                    "strict_reversals",
                    "outranked",
                    "reached",
                    "reached_and_emitted",
                )
            ]
            and total["unresolved"] == len(rows) - counts[1]
            and len(outranked_families)
            == diagnosis["summary"][arm]["families_any_outranked"]
            and second_reached == 0,
            "Conditional summary differs",
        )
        series[label] = counts
    return series


def material(root):
    stats = read(root / EV / "result.json")
    eligible = [r for r in stats["pages"] if r["eligible"]]
    require(
        len(eligible) == stats["eligible"] == 26 and len(stats["pages"]) == 46,
        "Unexpected registered denominator",
    )
    series = {
        "Preferred matching answer on both pages": [],
        "Bound both words in free writing": [],
    }
    for arm in ARMS:
        pref = free = 0
        for case in eligible:
            v = case[arm]
            (a, b), (c, d) = v["log_probabilities"]
            preferred = a > b and d > c
            require(preferred == v["both_strict"], "Strict preference mismatch")
            pref += preferred
            free += all(o["bound"] for o in v["outputs"])
        require(
            (pref, free)
            == (
                stats["summary"][arm]["both_prefer"],
                stats["summary"][arm]["free_both_bind"],
            ),
            "Count mismatch",
        )
        series["Preferred matching answer on both pages"].append(pref)
        series["Bound both words in free writing"].append(free)
    case = eligible[0]
    require(
        case["id"] == "dictionary/001"
        and all(
            not o["bound"] and not o["stop"] and o["steps"] == 72
            for arm in ARMS
            for o in case[arm]["outputs"]
        ),
        "First eligible failure differs",
    )
    cover = read(root / COVER)
    tier = cover["overall"]["tiers"]["page_bank_page_edit"]
    require(
        cover["admitted"] == tier["marker_retaining_complete"] == 94972
        and cover["audited"] == 100000
        and tier["complete"] == 94974,
        "Coverage and marker counts differ",
    )
    hashes = {
        str(p): sha((root / p).read_bytes())
        for p in (ARCHIVE, EV / "result.json", GOOD_ZIP, GOOD, COVER, DIAGNOSIS)
    }
    require(hashes[str(ARCHIVE)] == stats["raw_archive_sha256"], "Wrong swap archive")
    good = read(root / GOOD)
    require(
        hashes[str(GOOD_ZIP)] == good["archive"]
        and good["cases"]["s00"]["whole_restored"]["new_complete_two"],
        "Success differs",
    )
    examples = good["examples"]["whole_restored"]["first"]
    require(examples["case"] == "s00", "Whole-page output order differs")
    details, blobs = [], []

    def add(z, archive, member, row, quote, xy, max_width, full=False, prefix=False):
        orig = z.read(member)
        box, clip = strip(orig, row, quote, full, prefix)
        with Image.open(BytesIO(clip)) as image:
            w, h = image.size
        scale = min(0.76, max_width / w)
        d = dict(
            original=str(EV / "figure_ink" / f"strip-{len(details):02d}.png"),
            archive=str(archive),
            member=member,
            original_sha256=sha(orig),
            box_xyxy=box,
            readback=quote,
            display_sha256=sha(clip),
            box_css=[xy[0], xy[1] + (26 - h * scale) / 2, w * scale, h * scale],
        )
        details.append(d)
        blobs.append(clip)

    with ZipFile(root / ARCHIVE) as z:
        for side, x in enumerate((143, 399)):
            prefix = case["id"]
            src = f"{prefix}/{side}-page.png"
            strip(z.read(src), 0, "duodenum", True)
            a, b = (
                ("From Medieval Latin", "to its length,"),
                ("From length, Latin", "its Medieval from"),
            )[side]
            add(z, ARCHIVE, src, 1, a, (x, 256), 246)
            add(z, ARCHIVE, src, 2, b, (x, 285), 246)
            for j, arm in enumerate(ARMS):
                member = f"{prefix}/{arm}/{side}-answer.png"
                require(
                    sha(z.read(member)) == case[arm]["outputs"][side]["answer_sha256"],
                    "Wrong generated reply",
                )
                excerpt = (
                    (
                        "The came elements through Middle",
                        "The disease name from duodēnī",
                    ),
                    (
                        "The Medieval came Medieval Latin",
                        "The length, name from duodēnī",
                    ),
                )[j][side]
                add(z, ARCHIVE, member, 0, excerpt, (x, 314 + 31 * j), 246, prefix=True)
    with ZipFile(root / GOOD_ZIP) as z:
        member = examples["output"]
        blob = z.read(member)
        require(
            blob
            == (
                root / "models/attested_openings/example/grishaverse-answer.png"
            ).read_bytes(),
            "Wrong success PNG",
        )
        texts = [
            "The name is from Grisha + -verse.",
            "Grisha is the name of a prominent group of magic-users within the universe,",
            'named for the in-universe character "Sankt Grigori of the Wood", so ultimately',
            "from the given name Grisha (“diminutive of Grigori”).",
        ]
        with Image.open(BytesIO(blob)) as im:
            require(
                im.height == 160
                and im.crop((0, 32, im.width, 64)).getextrema() == (255, 255),
                "Group break differs",
            )
        for row, quote, y in zip(
            (0, 2, 3, 4), texts, (405, 436, 458, 480), strict=True
        ):
            add(z, GOOD_ZIP, member, row, quote, (16, y), 619, True)
    return conditional_counts(root, eligible), series, details, blobs, hashes


def check_exports(
    folder, series, details, blobs, *, name=NAME, categories=CATEGORIES, tick=100
):
    slide = "ppt/slides/slide1.xml"
    with ZipFile(folder / (name + ".pptx")) as z:
        node = ET.fromstring(z.read(slide))
        (c,) = node.findall(".//c:chart", NS)
        rid = "{" + NS["r"] + "}"
        part = resolve_member(z, slide, c.attrib[rid + "id"])
        chart = ET.fromstring(z.read(part))
        book_part = resolve_member(
            z, part, chart.find("c:externalData", NS).attrib[rid + "id"]
        )
        wb = load_workbook(BytesIO(z.read(book_part)), read_only=True, data_only=True)
        try:
            for j, ((label, values), s) in enumerate(
                zip(
                    series.items(),
                    chart.findall(".//c:barChart/c:ser", NS),
                    strict=True,
                )
            ):
                require(s.findtext("c:tx/c:v", namespaces=NS) == label, "Wrong legend")
                for key, expected in (("cat", categories), ("val", values)):
                    require(
                        plot_values(s, key) == list(map(str, expected)),
                        "Chart cache differs",
                    )
                    tab, region = s.findtext(
                        "c:" + key + "/*/c:f", namespaces=NS
                    ).rsplit("!", 1)
                    sheet = wb[tab.strip("'")]
                    require(
                        [v.value for row in sheet[region.replace("$", "")] for v in row]
                        == expected,
                        "Workbook differs",
                    )
                require(
                    sheet.cell(1, 2 * j + 2).value == label, "Workbook header differs"
                )
        finally:
            wb.close()
        for pic, b in zip(node.findall(".//p:pic", NS), blobs, strict=True):
            rel = pic.find("p:blipFill/a:blip", NS).attrib[rid + "embed"]
            require(z.read(resolve_member(z, slide, rel)) == b, "Wrong slide pixels")
    with fitz.open(folder / (name + ".pdf")) as doc:
        page = doc[0]
        require(
            len(doc) == 1 and page.rect == fitz.Rect(0, 0, 492, 420),
            "Plate size differs",
        )
        # Bind the PDF bars and their printed values to the same counts as the workbook.
        numbers = [
            w for w in page.get_text("words") if w[4].isdigit() and 55 < w[1] < 125
        ]
        ticks = {w[4]: w[1] for w in numbers if w[2] < 38}
        unit = (ticks["0"] - ticks[str(tick)]) / tick
        bars = [
            d["rect"]
            for d in page.get_drawings()
            if d["type"] == "f"
            and 55 < d["rect"].y0 <= d["rect"].y1 < 125
            and d["rect"].width > 10
        ]
        for bar, count in zip(
            bars, [v for values in series.values() for v in values], strict=True
        ):
            center = (bar.x0 + bar.x1) / 2
            labels = [
                w[4]
                for w in numbers
                if abs((w[0] + w[2]) / 2 - center) < 1 and 0 < bar.y0 - w[3] < 5
            ]
            require(
                abs(bar.height - unit * count) < 0.05 and labels == [str(count)],
                "Printed bar or count differs from frozen values",
            )
        images = page.get_image_info(xrefs=True)
        require(len(images) == len(blobs), "Missing visible evidence")
        for d, b in zip(details, blobs, strict=True):
            x, y, w, h = d["box_css"]
            box = np.array((x, y, x + w, y + h)) * 0.75
            (item,) = [v for v in images if np.max(np.abs(box - v["bbox"])) < 0.18]
            with Image.open(BytesIO(doc.extract_image(item["xref"])["image"])) as im:
                require(
                    (im.size, im.convert("RGB").tobytes()) == pixels(b),
                    "PDF changed specimen",
                )
        pix = page.get_pixmap(matrix=fitz.Matrix(4, 4))
        require(
            pixels((folder / (name + ".png")).read_bytes())
            == ((pix.width, pix.height), pix.samples),
            "PNG differs from PDF",
        )


def verify_figure(root=ROOT):
    root = Path(root)
    series, family_series, ds, bs, hashes = material(root)
    r = read(root / EV / "figure.json")
    require(
        r["file"] == NAME
        and r["series"] == series
        and r["sources"] == hashes
        and r["family_series"] == family_series
        and r["categories"] == CATEGORIES
        and r["details"] == ds
        and r["items"]
        == [dict(original=d["original"], sha256=d["display_sha256"]) for d in ds],
        "Incorrect provenance",
    )
    for d, b in zip(ds, bs, strict=True):
        require((root / d["original"]).read_bytes() == b, "Archived crop differs")
    folder = root / PAPER / "figures"
    require(
        r["outputs"] == {e: sha((folder / (NAME + e)).read_bytes()) for e in EXT},
        "Changed exports",
    )
    check_exports(folder, series, ds, bs)
    return dict(
        instances=len(ds),
        series=series,
        case="dictionary/001",
        coverage=[94972, 100000],
    )


def build():
    from scripts.figure_visual_boundary_origins import render

    series, family_series, ds, bs, h = material(ROOT)
    with TemporaryDirectory(prefix="paired-word-plate-") as tmp:
        folder = Path(tmp)
        for i, b in enumerate(bs):
            (folder / f"{i}.png").write_bytes(b)
        dims = render(
            folder,
            ds,
            series,
            name=NAME,
            slide=(ROOT / JS).read_text(),
            categories=CATEGORIES,
            title="Writing after two source words exchange places",
            subject="Conditional preference and free binding on familiar pictured dictionary pages",
        )
        check_exports(folder, series, ds, bs)
        for d, b in zip(ds, bs, strict=True):
            out = ROOT / d["original"]
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(b)
        for e in EXT:
            shutil.copyfile(folder / (NAME + e), ROOT / PAPER / "figures" / (NAME + e))
        result = dict(
            file=NAME,
            series=series,
            categories=CATEGORIES,
            family_series=family_series,
            dimensions=dims,
            sources=h,
            details=ds,
            items=[
                dict(original=d["original"], sha256=d["display_sha256"]) for d in ds
            ],
            selection="First eligible swap in registered order. Source excerpts contain each witness. Free excerpts start at word one. The comparison shows the complete Grishaverse whole-page restoration from the earlier 24-family confirmation.",
            display="Contiguous native PNG row rectangles; trim white side bearings, preserving every nonwhite pixel of each selected glyph. Coordinates are left, top, right exclusive, bottom exclusive.",
            outputs={e: sha((folder / (NAME + e)).read_bytes()) for e in EXT},
        )
        (ROOT / EV / "figure.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
    return verify_figure()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    print(
        json.dumps(verify_figure() if parser.parse_args().verify else build(), indent=2)
    )
