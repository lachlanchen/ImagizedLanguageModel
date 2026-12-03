"""Trace pictured usage examples and replies into two editable article figures."""

from argparse import ArgumentParser
from gzip import open as gzip_open
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
from lxml import etree
from openpyxl import load_workbook

from scripts.figure_clause_splice_language import EV, FIG
from scripts.figure_duan_visible_glyph import place_png, publish_plate
from scripts.figure_opening_choice import file_hash
from scripts.figure_reviewed_span_choice import ROOT
from scripts.figure_word_derivation import read, require, sha

EVAL = ROOT / "references/evidence/visual_usage_assessment"
WRITER = EVAL.parent / "visual_usage_writer"
MODEL = ROOT / "models/visual_usage_writer"


def add_image(record, blobs, case, member, data, x, y, scale, columns=None):
    raw_digest = sha(data)
    if columns:
        with Image.open(BytesIO(data)) as im:
            require(
                im.height == 32 and im.width % 32 == 0, "Expected one row of glyphs"
            )
            width = columns * 32
            rows = []
            start = 0
            while start < im.width:
                end = min(start + width, im.width)
                if end < im.width:
                    # Include the last complete space in this row; every original cell is retained.
                    ends = [
                        right
                        for right in range(start + 32, end + 1, 32)
                        if im.crop((right - 32, 0, right, 32)).getextrema()
                        == (255, 255)
                    ]
                    end = ends[-1] if ends else end
                rows.append((start, end))
                start = end
            wrapped = Image.new(im.mode, (width, len(rows) * 32), 255)
            for index, (start, end) in enumerate(rows):
                part = im.crop((start, 0, end, 32))
                wrapped.paste(part, (0, index * 32))
                require(
                    wrapped.crop(
                        (0, index * 32, part.width, (index + 1) * 32)
                    ).tobytes()
                    == part.tobytes(),
                    "Glyphs changed during line wrapping",
                )
            source_size = list(im.size)
            buffer = BytesIO()
            wrapped.save(buffer, format="PNG")
            data = buffer.getvalue()
    place_png(
        record["details"], blobs, case, member.split("/")[-1], member, data, x, y, scale
    )
    record["details"][-1].update(original_png=raw_digest, wrap_columns=columns)
    if columns:
        record["details"][-1].update(
            original_size=source_size,
            display_size=list(wrapped.size),
            source_row_extents=[list(span) for span in rows],
        )


def label(record, text, x, y, heading=False):
    record["layout"]["labels"].append(
        [
            text,
            x,
            y,
            648 - x,
            23,
            17 if heading else 13,
            "heading" if heading else "axis",
        ]
    )


def base(name, height, columns, table, table_height, score):
    return dict(
        file=name,
        score=file_hash(EVAL / "score.json"),
        freeze=score["freeze_sha256"],
        archive=score["files"]["specimens.zip"],
        details=[],
        table=table,
        layout=dict(
            width=656,
            height=height,
            labels=[],
            table=dict(x=4, y=28, height=table_height, columns=columns, size=13),
        ),
        notes="Native strips from English Wiktionary contributors via Kaikki (CC BY-SA 4.0), "
        "with released typesetting and model answers. A wrapped strip preserves every 32-pixel tile.",
    )


def specimen(z, raw, group, role):
    meta = json.loads(z.read(group + "/case.json"))
    member = group + "/" + role + ".png"
    data = z.read(member)
    key = meta["png_sha256"][role]
    require(
        sha(data) == key and data == raw.read(key + ".png"),
        "Specimen differs from frozen PNG",
    )
    return meta["id"], member, data


def selection(score, z, raw):
    counts = score["choice"]["arms"]
    arms = ("calibrated", "conditional", "lexical", "exchange", "head_only")
    table = [
        ["Definition selection", "Adjusted", "Raw", "Lexical", "Exchange", "Head only"]
    ]
    for title, field in (
        ("Correct usages (408)", "individual"),
        ("Both correct (204)", "both"),
    ):
        table.append([title, *[str(counts[a][field]) for a in arms]])
    r = base(
        "Selecting_two_senses_of_one_headword",
        487,
        [190, 92, 73, 84, 107, 102],
        table,
        75,
        score,
    )
    b = []
    label(r, "a   Selecting supplied definitions", 4, 0, True)
    label(r, "b   First paired gain over lexical selection", 4, 119, True)
    label(r, "Head", 4, 147)
    label(r, "Usage", 65, 147)
    label(r, "Adjusted writer · selected definition", 165, 147)
    label(r, "c   First paired loss to lexical selection", 4, 285, True)
    label(r, "Chinese usage", 4, 314)
    label(r, "Adjusted writer · selected definition", 322, 314)
    label(r, "Lexical choice for the second usage", 4, 430)
    for group, placements in (
        (
            "vs_lexical_first_gain",
            [
                ("head", 4, 172, 0.8, None),
                ("example_0", 65, 172, 0.85, None),
                ("example_1", 65, 211, 0.85, None),
                ("example_0_choice_calibrated", 165, 172, 0.61, None),
                ("example_1_choice_calibrated", 165, 211, 0.56, 27),
            ],
        ),
        (
            "vs_lexical_first_loss",
            [
                ("example_0", 4, 340, 0.65, None),
                ("example_1", 4, 382, 0.56, None),
                ("example_0_choice_calibrated", 322, 340, 0.60, None),
                ("example_1_choice_calibrated", 322, 382, 0.60, None),
                ("example_1_choice_lexical", 4, 452, 0.65, None),
            ],
        ),
    ):
        for role, x, y, scale, wrap in placements:
            case, member, data = specimen(z, raw, group, role)
            require(case == score["specimen_ids"][group], "Paired selection differs")
            add_image(r, b, case, member, data, x, y, scale, wrap)
    return r, b


def free(score, z, raw):
    fit = read(MODEL / "fit.json")
    ledger = MODEL / "training.jsonl.gz"
    require(file_hash(ledger) == fit["files"][ledger.name], "Training ledger differs")
    with gzip_open(ledger, "rt") as stream:
        steps = [json.loads(line) for line in stream]
    require(
        [r["step"] for r in steps] == list(range(1, 2401)), "Training updates differ"
    )
    means = []
    for start in range(0, 2400, 400):
        values = [
            r["loss"] for r in steps[start : start + 400] if r["task"] == "definition"
        ]
        require(len(values) == 200, "Definition batch count differs")
        means.append(sum(values) / len(values))
    table = [["Free writer", "Learned end", "At 192-glyph cap", "Exact definition"]]
    for title, arm in (
        ("Full usage (408)", "conditioned"),
        ("Head only (408)", "head_only"),
    ):
        result = score["free"]["arms"][arm]
        table.append(
            [
                title,
                str(result["stops"]["eos"]),
                str(result["stops"]["cap"]),
                str(result["individual"]),
            ]
        )
    r = base(
        "Writing_an_English_sense_from_Chinese_usage",
        498,
        [170, 150, 165, 163],
        table,
        64,
        score,
    )
    r["layout"]["table"]["y"] = 151
    r["trainingCurve"] = dict(
        intervals=[f"{i+1}–{i+400}" for i in range(0, 2400, 400)],
        means=[round(value, 3) for value in means],
    )
    r["fit"] = file_hash(MODEL / "fit.json")
    r["training_ledger"] = file_hash(ledger)
    b = []
    label(r, "a   Training definition loss (nats per glyph or end event)", 4, 0, True)
    label(r, "b   First development pair · honorific and experience", 4, 233, True)
    label(
        r, "c   First pair in the masked sample · period and discipline", 4, 367, True
    )
    for y in (263, 397):
        label(r, "Head", 4, y)
        label(r, "Chinese usage", 68, y)
        label(r, "Free English reply", 168, y)
    group = "free_first_failure"
    for role, x, y, scale in [
        ("head", 4, 287, 0.78),
        ("example_0", 68, 287, 0.78),
        ("example_1", 68, 327, 0.78),
        ("example_0_free_conditioned", 168, 287, 0.63),
        ("example_1_free_conditioned", 168, 327, 0.63),
    ]:
        case, member, data = specimen(z, raw, group, role)
        require(case == score["specimen_ids"][group], "First free failure differs")
        add_image(r, b, case, member, data, x, y, scale)
    review = EVAL / "review"
    summary = read(review / "summary.json")
    require(
        summary["score_sha256"] == r["score"] and summary["headwords"] == 24,
        "Review join differs",
    )
    for name, key in summary["files"].items():
        require(file_hash(review / name) == key, "Review file differs: " + name)
    r["review"] = file_hash(review / "summary.json")
    cards = {c["id"]: c for c in read(review / "F/packet.json")["cards"]}
    idx = score["panel_ids"][0]
    mapped = {
        v["position"]: cards[k]
        for k, v in read(review / "F/mapping.json")["mapping"].items()
        if v["head_id"] == idx and "conditioned" in v["arms"]
    }
    require(set(mapped) == {0, 1}, "Masked pair differs")
    with ZipFile(review / "F/pixels.zip") as packet:
        for pos, role, x, y, scale in [
            (0, "head", 4, 421, 0.78),
            (0, "example", 68, 421, 0.78),
            (1, "example", 68, 461, 0.78),
            (0, "answer", 168, 421, 0.63),
            (1, "answer", 168, 461, 0.63),
        ]:
            card = mapped[pos]
            member = card[role + "_png"] + ".png"
            data = raw.read(member)
            require(
                sha(data) + ".png" == member and data == packet.read(member),
                "Masked pixels differ",
            )
            add_image(r, b, idx, "F/" + member, data, x, y, scale)
            r["details"][-1].update(card=card["id"], role=role)
    return r, b


def publish(kind, build=False):
    score = read(EVAL / "score.json")
    require(
        score["freeze_sha256"] == file_hash(WRITER / "freeze.json"),
        "Source freeze differs",
    )
    require(
        file_hash(EVAL / "specimens.zip") == score["files"]["specimens.zip"]
        and file_hash(WRITER / "pixels.zip")
        == read(WRITER / "freeze.json")["files"]["pixels.zip"],
        "Frozen PNG archive differs",
    )
    with ZipFile(EVAL / "specimens.zip") as z, ZipFile(WRITER / "pixels.zip") as raw:
        record, blobs = {"free": free, "choice": selection}[kind](score, z, raw)
    result = publish_plate(
        record,
        blobs,
        EV / f"visual_usage_{kind}_figure.json",
        (114, 164) if kind == "free" else (21, 78),
        build,
    )
    if kind == "free":
        curve = record["trainingCurve"]
        with ZipFile(FIG / (record["file"] + ".pptx")) as slides:
            (chart_name,) = [
                name
                for name in slides.namelist()
                if "/charts/" in name and name.endswith(".xml")
            ]
            chart = etree.fromstring(slides.read(chart_name))
            values = chart.xpath(
                '//*[local-name()="lineChart"]/*[local-name()="ser"]/*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]/text()'
            )
            require(
                list(map(float, values)) == curve["means"], "Native line series differs"
            )
            (workbook,) = [n for n in slides.namelist() if n.endswith(".xlsx")]
            book = load_workbook(BytesIO(slides.read(workbook)), read_only=True)
            require(
                list(book.active.values)[1:]
                == list(zip(curve["intervals"], curve["means"], strict=True)),
                "Native chart workbook differs",
            )
            book.close()
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for kind in ("free", "choice"):
        publish(kind, not args.verify)
