"""Write two clauses from a native source PNG. Positions and text are inferred from ink."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from ilm.visual_lm.grounded_ink import render_answer
from scripts.read_event_arguments import ROOT, clauses, ink_png

DEFAULT = ROOT / "models/visual_clause_splice/model.pkl"


def source_words(page):
    groups = clauses(page)
    if len(groups) != 1:
        raise ValueError("Expected one nonempty source with optional line wrapping")
    return groups[0]


def write_page(writer, page, *, copy=True):
    return render_answer(writer.write(source_words(page), copy=copy))


def main(argv=None):
    from ilm.visual_lm.clause_splice import ClauseSpliceWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument(
        "--no-copy", action="store_true", help="Disable the copied clause opening"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    with Image.open(args.source) as page:
        answer = write_page(
            ClauseSpliceWriter.load(args.model), page, copy=not args.no_copy
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as f:
        f.write(ink_png(answer))
        f.flush()
        os.link(f.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
