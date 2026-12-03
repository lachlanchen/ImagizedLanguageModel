"""Generate English definition ink from one pictured Chinese headword and usage."""

import argparse
import json
from pathlib import Path

import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts.write_visual_usage import native, draw_free


@torch.inference_mode()
def generate(net, inv, head, example):
    h, hbank = native(head)
    x, xbank = native(example)
    bank = hbank | xbank
    if bank.keys() - inv.ids.keys():
        inv.add(bank, bank)
        net.update_ink(inv)
    src = motor.pad([motor.source(inv.ids_of(h), inv.ids_of(x))], net.emb.weight.device)
    logits = net.cue_logits(src)[0].float()
    best = int(logits.argmax())
    png, stop, length = draw_free(inv, net.free(src)[0])
    return png, dict(
        stop=stop,
        length=length,
        cue_index=best,
        cue_word=net.cue_words[best],
        cue_logit=float(logits[best]),
        cue_probability=float(logits.softmax(-1)[best]),
        slot_weight=float((logits / 0.5).softmax(-1)[best]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--example", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    net, inv = CueWriter.load(args.model)
    png, trace = generate(net, inv, args.head.read_bytes(), args.example.read_bytes())
    args.output.write_bytes(png)
    if args.trace:
        args.trace.write_text(json.dumps(trace, indent=2) + "\n")


if __name__ == "__main__":
    main()
