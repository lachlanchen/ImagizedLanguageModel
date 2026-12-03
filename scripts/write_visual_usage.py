"""Write an English definition or select a supplied native definition from a Chinese usage PNG."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import torch

from ilm.visual_lm import usage_writer as motor

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/visual_usage_writer"
LEXICAL = ROOT / "models/kaikki_lexical_sense/baseline.pkl"


def png(image):
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def open_png(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.format != "PNG":
            raise ValueError("Expected an original PNG strip")
        return im.copy()


def native(raw):
    return motor.read_image(open_png(raw))


def draw_free(inv, result):
    ids, stop = result
    if (
        stop not in ("eos", "cap")
        or len(ids) > motor.CAP
        or (stop == "cap" and len(ids) != motor.CAP)
    ):
        raise ValueError("Invalid physical end event")
    if not all(i in inv.output for i in ids):
        raise ValueError("Free output outside trained motor inventory")
    return (
        png(motor.image_from_ink([inv.blobs[i - motor.OFFSET] for i in ids])),
        stop,
        len(ids),
    )


class PageWriter:
    def __init__(self, net, inventory, lexical=None):
        self.net = net.eval()
        self.inv = inventory
        self.lexical = lexical

    def register(self, strips):
        # New shapes supply actual pooled pixels. Never assign a new learned embedding.
        unseen = {}
        result = []
        for raw in strips:
            seq, bank = native(raw)
            unseen.update((k, v) for k, v in bank.items() if k not in self.inv.ids)
            result.append(seq)
        if unseen:
            self.inv.add(unseen, unseen)
            self.net.update_ink(self.inv)
        return result

    def generate(self, head, example, blind=False):
        h, x = self.register([head, example])
        src = motor.source(self.inv.ids_of(h), () if blind else self.inv.ids_of(x))
        dev = self.net.emb.weight.device
        return draw_free(self.inv, self.net.free(motor.pad([src], dev))[0])

    def evaluate(self, requests):
        """Each (head PNG, example PNG, ordered candidate PNGs) is a separate decision."""
        seqs = []
        for h, x, options in requests:
            if not options:
                raise ValueError("Selection requires at least one candidate")
            head, example, *candidates = self.register([h, x, *options])
            seqs.append((head, example, candidates))
        queries = [(self.inv.ids_of(h), self.inv.ids_of(x)) for h, x, _ in seqs]
        candidates = [[self.inv.ids_of(y) for y in opts] for _, _, opts in seqs]
        measured = motor.evaluate_queries(self.net, queries, candidates)
        results = []
        for row, (_, x, options) in zip(measured, seqs, strict=True):
            scores = {k: row[k] for k in ("conditional", "head_only", "calibrated")}
            if self.lexical is not None:
                scores["lexical"] = self.lexical.scores(x, options)
            results.append(
                (
                    scores,
                    draw_free(self.inv, row["free"]),
                    draw_free(self.inv, row["blind_free"]),
                )
            )
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument(
        "--mode",
        choices=(
            "conditioned",
            "blind_free",
            "calibrated",
            "conditional",
            "head_only",
            "first",
            "lexical",
        ),
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--lexical", type=Path, default=LEXICAL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    a = parser.parse_args()
    if a.threads < 1:
        parser.error("Threads must be positive")
    torch.set_num_threads(a.threads)
    head, example = [p.read_bytes() for p in (a.head, a.example)]
    mode = a.mode or ("calibrated" if a.candidate else "conditioned")
    lex = None
    if mode == "lexical":
        from ilm.visual_lm.kaikki_lexical import Baseline

        lex = Baseline.load(a.lexical)
    w = PageWriter(*motor.Writer.load(a.model, a.device), lexical=lex)
    if mode in ("conditioned", "blind_free"):
        raw, stop, length = w.generate(head, example, mode == "blind_free")
        trace = dict(mode=mode, stop=stop, length=length)
    else:
        opts = [p.read_bytes() for p in a.candidate]
        if not opts:
            parser.error("Selection requires one or more --candidate PNGs")
        scores, _, _ = w.evaluate([(head, example, opts)])[0]
        index = (
            0
            if mode == "first"
            else max(range(len(opts)), key=scores[mode].__getitem__)
        )
        raw = opts[index]
        trace = dict(
            mode=mode,
            index=index,
            scores=scores,
            length=len(native(raw)[0]),
            stop="selected",
        )
    a.output.write_bytes(raw)
    if a.trace:
        a.trace.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    print(mode, trace["stop"], trace["length"])


if __name__ == "__main__":
    main()
