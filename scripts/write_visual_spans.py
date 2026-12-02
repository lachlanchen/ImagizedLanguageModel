"""Write two clauses from an aligned pictured sentence using a fitted optical grammar."""

import argparse
from pathlib import Path

from PIL import Image
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("answer", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--arm",
        choices=("flexible", "fixed", "reader", "reviewed", "ordered", "pooled"),
        default="flexible",
    )
    parser.add_argument(
        "--chooser",
        type=Path,
        default=MODEL.parent / "reviewed_span_choice/chooser.json.gz",
        help="Fitted selector for the reviewed arm",
    )
    parser.add_argument(
        "--finite-model",
        type=Path,
        default=MODEL.parent / "finite_subject_writer/reader.npz",
        help="Treebank-trained finite-clause reader",
    )
    opts = parser.parse_args()
    if opts.arm in ("ordered", "pooled"):
        from ilm.visual_lm.finite_clause_writer import FiniteClauseWriter

        reader = FiniteClauseWriter(opts.finite_model, opts.chooser, opts.model)

        def write(page):
            return reader.answer(page, ordered=opts.arm == "ordered")
    elif opts.arm == "reviewed":
        from ilm.visual_lm.reviewed_span_choice import ReviewedWriter

        write = ReviewedWriter(opts.chooser, opts.model).answer
    else:
        writer = SpanImageWriter(opts.model)

        def write(page):
            return writer.answer(page, opts.arm)

    with Image.open(opts.page) as page:
        answer, rule = write(page)
    with opts.answer.open("xb") as output:
        answer.save(output, format="PNG")
    print(
        "Quoted the pictured source" if rule is None else f"Applied learned rule {rule}"
    )


if __name__ == "__main__":
    main()
