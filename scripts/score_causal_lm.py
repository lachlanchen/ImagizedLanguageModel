"""Bits per character that a causal language model in Hugging Face format gives to a text file.
The text is tokenised whole and scored in windows of `--window` tokens, each window starting afresh
(after the model's begin-of-sequence token if it has one). Bits per character = total bits over the
number of characters of the text. Used to score the baseline (MiniMind's released models) on the same
text as the count model.

  python3 scripts/score_causal_lm.py --model DIR --text FILE [--window 512] [--chars N]
"""

import argparse
import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--chars", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    text = open(a.text, encoding="utf-8").read()
    text = text[: a.chars] if a.chars else text
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    bos = tok.bos_token_id
    t0, nats = time.time(), 0.0
    with torch.no_grad():
        for s in range(0, len(ids), a.window):
            piece = ids[s : s + a.window]
            x = torch.tensor([([bos] if bos is not None else []) + piece])
            logp = torch.log_softmax(model(x).logits[0].double(), -1)
            if bos is not None:  # every token of the window is predicted
                nats -= float(logp[torch.arange(len(piece)), torch.tensor(piece)].sum())
            else:  # the first token of a window has nothing before it: charged at the uniform rate
                nats -= float(logp[torch.arange(len(piece) - 1), torch.tensor(piece[1:])].sum()) - math.log(1.0 / model.config.vocab_size)
    print(json.dumps(dict(model=a.model, text=a.text, characters=len(text), tokens=len(ids), characters_per_token=len(text) / len(ids), window=a.window, parameters=sum(p.numel() for p in model.parameters()),
                          bits_per_character=nats / math.log(2) / len(text), bits_per_token=nats / math.log(2) / len(ids), cpu_seconds=round(time.time() - t0, 1), begins_with_bos=bos is not None)))


if __name__ == "__main__":
    main()
