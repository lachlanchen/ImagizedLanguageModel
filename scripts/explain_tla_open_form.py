"""Render a native Egyptian line, marking readings inferred for new spellings."""

import argparse
from pathlib import Path

from lxml import etree, html
from ilm.tla_open_spelling import OpenReader
from scripts.explain_tla_reading import ROOT, reading_page


def open_page(raw, reading):
    tree = html.fromstring(reading_page(raw, reading))
    if reading["mode"] == "nearest":
        footer = tree.xpath("//footer")[0]
        footer.text = (
            "For unseen spellings, the reader pools analyses of the closest training "
            "spellings by sign-edit distance. Familiar spellings use the contextual reader. "
            + footer.text.split(". ", 1)[1]
        )
    for word in reading["words"]:
        if word["status"] != "open_spelling":
            continue
        row = tree.get_element_by_id(f'word-{word["word"]}')
        cell = row.xpath("./td")[1]
        note = etree.SubElement(cell, "small")
        note.text = "Unseen spelling · inferred from other training examples"
    return html.tostring(tree, encoding="unicode", doctype="<!doctype html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="Native 32-pixel-high PNG")
    group.add_argument("--text", help="Linear hieroglyphs with spaces between words")
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/tla_open_spelling_reader"
    )
    parser.add_argument(
        "--mode",
        choices=("ordered", "nearest", "bag"),
        default="ordered",
        help="How to read unseen spellings. The published example pages use ordered.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source is None:
        from scripts.etym.tla_translation_data import encode, pack

        palette = {}
        raw = pack(encode(args.text, "source", palette), palette)
    else:
        if args.source.resolve() == args.output.resolve():
            parser.error("Supply different source and output paths")
        raw = args.source.read_bytes()
    reading = OpenReader.load(args.model).predict(raw, mode=args.mode)
    args.output.write_text(open_page(raw, reading), encoding="utf-8")


if __name__ == "__main__":
    main()
