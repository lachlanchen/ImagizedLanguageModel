"""Render an article paragraph and a selected sentence as the visual editor's input."""

import argparse
from pathlib import Path
import sys

from ilm.visual_lm.standalone_page import pack
from scripts.natural_reason_data import runs


def select_span(paragraph, sentence, span):
    if span is not None:
        start, end = span
        if not 0 <= start < end <= len(paragraph):
            raise ValueError("Span must be a nonempty half-open range in the paragraph")
        return start, end
    if not sentence:
        raise ValueError("Supply a nonempty sentence")
    start = paragraph.find(sentence)
    if start < 0:
        raise ValueError("Selected sentence was not found in the paragraph")
    if paragraph.find(sentence, start + 1) >= 0:
        raise ValueError(
            "The sentence appears more than once; select an occurrence with --span"
        )
    return start, start + len(sentence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paragraph", type=Path, help="UTF-8 text file (default: standard input)"
    )
    parser.add_argument("--title", required=True)
    parser.add_argument("--section", default="")
    focus = parser.add_mutually_exclusive_group(required=True)
    focus.add_argument(
        "--sentence", help="Exact sentence as it appears in the paragraph"
    )
    focus.add_argument(
        "--span",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="Character offsets, exclusive end",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paragraph = (
        args.paragraph.read_text(encoding="utf-8")
        if args.paragraph
        else sys.stdin.read()
    )
    try:
        lo, hi = select_span(paragraph, args.sentence, args.span)
        fields = dict(
            title=args.title,
            section=args.section,
            before=paragraph[:lo],
            sentence=paragraph[lo:hi],
            after=paragraph[hi:],
        )
        regions = {field: runs(value) for field, value in fields.items()}
        if not regions["sentence"]:
            raise ValueError("The selected sentence contains no visible ink")
        pack(regions).save(args.output, format="PNG")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
