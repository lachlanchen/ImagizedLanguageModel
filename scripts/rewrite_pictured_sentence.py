"""Apply a learned English phrase rewrite to a sentence shown as aligned glyphs."""

import argparse
import json
from pathlib import Path

from PIL import Image

from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.optical_rewrite import OpticalRewrite
from ilm.visual_lm.reason_passage import PassageReader

MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Pictured sentence, or dictionary page with --question",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--rules",
        default=MODELS / "grounded_optical_rewrite" / "rules.zip",
        type=Path,
        help="Learned optical rule archive",
    )
    parser.add_argument(
        "--question",
        type=Path,
        help="Select the explanation on a dictionary page using the pictured training question",
    )
    parser.add_argument(
        "--gate",
        choices=["always", "rule", "context"],
        default="always",
        help="Choose the learned apply-or-keep decision, or always apply matching substitutions",
    )
    args = parser.parse_args()
    if args.gate == "always":
        editor = OpticalRewrite(args.rules)
    else:
        from ilm.visual_lm.contextual_rewrite import ContextualRewrite

        editor = ContextualRewrite(
            args.rules, MODELS / "contextual_optical_edit", args.gate
        )
    with Image.open(args.input) as src:
        given = src.convert("L")
    if args.question:
        selector = PassageReader(MODELS / "visual_reason_passage" / "contextual.npz")
        with Image.open(args.question) as q:
            selected, _ = selector.answer(given, q)
        given = picture(selected)
    reply, edits = editor.rewrite(given)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reply.save(args.output, format="PNG", compress_level=1)
    print(json.dumps({"phrase_replacements": len(edits), "output": str(args.output)}))


if __name__ == "__main__":
    main()
