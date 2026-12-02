"""Read a pictured dictionary question or continue a glyph stream on CPU."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm.dictionary_stream import DictionaryStream, read_strip, strip
from scripts.etym.dictionary_stream import WEIGHTS, tile


def rendered(text):
    if not text:
        raise ValueError("Empty input")
    return np.stack([tile(ch) for ch in text])


class Writer:
    def __init__(self, weights=WEIGHTS, arm="reader"):
        if arm not in ("reader", "varied", "repeated"):
            raise ValueError("Unknown checkpoint")
        self.alphabet = np.load(weights / "alphabet.npy", allow_pickle=False)
        self.net = DictionaryStream(len(self.alphabet)).eval()
        self.net.load_state_dict(load_file(str(weights / (arm + ".safetensors"))))

    @torch.inference_mode()
    def answer(self, page, question):
        if not 0 < len(page) <= 160 or not 0 < len(question) <= 160:
            raise ValueError("Expected 1 to 160 pictured cells in each strip")
        p, q = [
            self.net.optical(torch.from_numpy(x.copy()))[None] for x in (page, question)
        ]
        scores = self.net.spans(
            p, torch.tensor([len(page)]), q, torch.tensor([len(question)])
        )
        start, end = self.net.choose(scores)[0].tolist()
        return page[start : end + 1].copy()

    @torch.inference_mode()
    def write(self, prefix, n):
        if not len(prefix) or n < 1:
            raise ValueError("A prefix and a positive continuation length are required")
        alphabet = self.net.optical(torch.from_numpy(self.alphabet))
        logits, state = self.net.language(
            self.net.optical(torch.from_numpy(prefix.copy()))[None]
        )
        emitted = []
        for _ in range(n):
            choice = int(logits[0, -1].argmax())
            emitted.append(self.alphabet[choice])
            logits, state = self.net.language(alphabet[choice][None, None], state)
        return np.stack(emitted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--arm", choices=("reader", "repeated", "varied"), default="reader")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--page-png", type=Path)
    sources.add_argument("--page", help="Render this string as the input strip")
    question = p.add_mutually_exclusive_group(required=True)
    question.add_argument("--question-png", type=Path)
    question.add_argument("--question")
    question.add_argument("--continue-glyphs", type=int, metavar="COUNT")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    w = Writer(a.weights, a.arm)
    page = read_strip(a.page_png) if a.page_png else rendered(a.page)
    if a.continue_glyphs is not None:
        cells = w.write(page, a.continue_glyphs)
    else:
        q = read_strip(a.question_png) if a.question_png else rendered(a.question)
        cells = w.answer(page, q)
    strip(cells).save(a.output)


if __name__ == "__main__":
    main()
