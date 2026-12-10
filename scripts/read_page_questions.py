"""Answer successive pictured questions about one pictured English passage."""
import argparse
import json
from pathlib import Path

import torch

from ilm.visual_lm.causal_glyph_writer import write_strip
from ilm.visual_lm.optical_passage_qa import word_runs
from ilm.visual_lm.portable_writer import read_image
from scripts.answer_optical_passage_qa import load, visual_words


class PreparedPage:
    """Own one page and its question-independent features for a read-only model."""

    @torch.inference_mode()
    def __init__(self, net, encoder, passage):
        self.passage = passage.copy()
        self.runs = word_runs(self.passage)
        if not 1 <= len(self.runs) <= 192:
            raise ValueError("Expected 1–192 passage words")
        self.net = net
        self.encoder = encoder
        self.device = net.sketch.device
        self.size = torch.tensor([len(self.runs)], device=self.device)
        words = [self.passage[s:e] for s, e in self.runs]
        self.features = visual_words(net, encoder, words)[None]
        self.widths = torch.as_tensor(self.runs[:, 1] - self.runs[:, 0], device=self.device)[None]

    @torch.inference_mode()
    def _predict(self, question, confidence):
        runs = word_runs(question)
        if not 1 <= len(runs) <= 32:
            raise ValueError("Expected 1–32 question words")
        words = [question[s:e] for s, e in runs]
        q = visual_words(self.net, self.encoder, words)[None]
        size = torch.tensor([len(runs)], device=self.device)
        scores, trims = self.net(self.features, self.size, q, size)
        left, right, trim_left, trim_right = self.net.select(scores, trims, self.size, self.widths)[0].tolist()
        start = int(self.runs[left, 0] + trim_left)
        end = int(self.runs[right, 1] - trim_right)
        result = (self.passage[start:end].copy(), (start, end))
        if not confidence:
            return result
        n = len(self.runs)
        ends = torch.arange(n, device=self.device)[:,None] + torch.arange(self.net.max_span, device=self.device)
        pair = scores[0,:,0,None] + scores[0,ends.clamp(max=n-1),1]
        masses = pair.masked_fill(ends >= n, -torch.inf).flatten().softmax(0)
        return result[0], result[1], float(masses.max())

    def answer(self, question):
        return self._predict(question, False)

    def answer_with_confidence(self, question):
        return self._predict(question, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passage", required=True, type=Path)
    parser.add_argument("--question", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    net, encoder = load()
    page = PreparedPage(net, encoder, read_image(args.passage, None))
    answers = [page.answer(read_image(path, None)) for path in args.question]
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, (path, (pixels, (start, end))) in enumerate(zip(args.question, answers), 1):
        filename = f"answer-{i}.png"
        write_strip(pixels, args.output / filename)
        results.append(dict(question=str(path), output=filename, start_cell=start, end_exclusive=end))
    text = json.dumps(results, ensure_ascii=False, indent=2)
    (args.output / "answers.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
