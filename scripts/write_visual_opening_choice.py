"""Write pictured clauses from a single aligned source PNG using a trusted local model."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.opening_choice import OpeningChoiceWriter
from scripts.read_event_arguments import ROOT, ink_png
from scripts.write_visual_clause_splice import source_words

DEFAULT = ROOT / "models/visual_opening_choice/model.pkl"


def write_page(writer, page, *, bank=True):
    return render_answer(writer.write(source_words(page), bank=bank))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Native aligned source PNG")
    parser.add_argument("output", type=Path, help="New answer PNG")
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument(
        "--no-bank", action="store_true", help="Omit literal-bank votes"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    writer = OpeningChoiceWriter.load(args.model)
    with Image.open(args.source) as page:
        answer = write_page(writer, page, bank=not args.no_bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as tmp:
        tmp.write(ink_png(answer))
        tmp.flush()
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
