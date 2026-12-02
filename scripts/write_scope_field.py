"""Answer an optical dictionary request on an origin page or historical-form page."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.scope_field import OPERATIONS, load_reader
from scripts.write_lexical_clause import load as load_clause, read_page
from scripts.write_pictured_origin_prose import load as load_origin

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/scope_field"


class ScopeWriter:
    def __init__(self, mode="persistent"):
        self.reader = load_reader(MODEL / f"{mode}.safetensors")
        self.origin = load_origin(
            ROOT / "models/evidenced_origin/supported_narrow.safetensors"
        )
        self.clause = load_clause()
        self.cues = [
            read_strip(ROOT / "models/optical_question/cues" / f"{i}.png")
            for i in range(4)
        ]
        self.cues.extend(
            read_strip(MODEL / "cues" / f"{name}.png") for name in OPERATIONS[4:]
        )

    def write_selected(self, page, choice):
        heading, keys, values = page
        stages = [a.tobytes() for a in self.cues[4:]]
        historical = all(k.tobytes() in stages for k in keys)
        if historical != (choice >= 4):
            return np.empty((0, 32, 32), np.uint8), False
        if historical:
            if self.cues[choice].tobytes() not in [k.tobytes() for k in keys]:
                return np.empty((0, 32, 32), np.uint8), False
            y, _, actions = self.clause.answer(heading, self.cues[choice], keys, values)
        else:
            y, actions = self.origin.write(self.cues[choice], keys, values)
        return y, actions[-1] == 0

    def answer(self, page, question):
        logits, _, _ = self.reader.inspect(question)
        return self.write_selected(page, int(logits.argmax()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", type=Path)
    group.add_argument("--question-text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reader", choices=("local", "persistent"), default="persistent"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.question is not None:
        q = read_strip(args.question)
    else:
        from scripts.write_dictionary_stream import rendered

        q = rendered(args.question_text)
    y, stop = ScopeWriter(args.reader).answer(read_page(args.page), q)
    if not len(y):
        raise SystemExit("The predicted field is unavailable on this page")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    strip(y).save(args.output)
    print(f"{len(y)} glyph cells; stopped={stop}")


if __name__ == "__main__":
    main()
