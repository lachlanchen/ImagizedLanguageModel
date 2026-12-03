"""Write native clause groups from one source PNG and a restored coordination model."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image
from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
from ilm.visual_lm.coordination_endpoint import CoordinationEndpointWriter
from ilm.visual_lm.grounded_ink import render_answer
from scripts.read_event_arguments import ROOT, ink_png
from scripts.write_visual_clause_splice import source_words

MODEL = ROOT / "models/visual_coordination_endpoint/model.pkl"
BOUNDARY = ROOT / "models/visual_clause_boundary"


def replies(writer, boundary, page):
    words = source_words(page)
    plan = writer.plan(words)
    base, decision = boundary.answer(page)
    return (
        dict(
            learned=writer.realize(words, plan, base),
            one_word=writer.realize(words, plan, base, one_word=True),
            boundary=base,
        ),
        plan,
        decision,
    )


def main(argv=None):
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--arm", choices=("learned", "one_word", "boundary"), default="learned"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    writer = CoordinationEndpointWriter.load(args.model)
    boundary = ClauseBoundaryWriter(BOUNDARY, "learned")
    with Image.open(args.source) as page:
        groups, _, _ = replies(writer, boundary, page)
        blob = ink_png(render_answer(groups[args.arm]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as f:
        f.write(blob)
        f.flush()
        os.link(f.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
