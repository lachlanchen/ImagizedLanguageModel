"""Let a token learner that has read MiniMind's token stream write. For each prompt the learner reads the prompt's tokens
after the stream (without learning from them) and then writes, question by question, at the given temperature; its state
is restored after each prompt, so every prompt meets the same learner. Nothing written is learned from.

    python3 scripts/write_with_token_learner.py <saved learner folder> <tokens read> [--n 120] [--temperature 0.8] [--out file.json]

The learner folder is one written by `Mixer.save` (for instance data/e70/state after E70's pass); <tokens read> is how
many tokens of data/e65/tokens.raw it has read. Prompts are the PROMPTS below (two Chinese questions in the form of the
records of MiniMind's text, one English, one asking for code).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm import mixer  # noqa: E402

PROMPTS = ["请介绍一下长城的历史。", "如何保持健康的生活方式？", "Tell me about the moon.", "用Python写一个函数，计算两个数的和。"]
KEEP = ("si", "su", "cur", "curw", "last_member", "mtab", "curp", "mvec", "mstate", "fstate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("read", type=int)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "data/minimind/MiniMind2-Small")
    m = mixer.Mixer.load(a.state)
    stream = np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[: a.read]
    line = tok("\n", add_special_tokens=False)["input_ids"][0]
    out = []
    for k, prompt in enumerate(PROMPTS):
        keep = {s: getattr(m, s).copy() for s in KEEP if hasattr(m, s)}
        p = np.asarray(tok(prompt, add_special_tokens=False)["input_ids"], np.int64)
        ids = np.concatenate([np.asarray(stream), [line], p])  # a new passage begins with the prompt
        t0 = time.process_time()
        m.read(ids, a.read, len(ids), learn=False)
        w = m.write(ids, a.n, temperature=a.temperature, seed=a.seed + k)
        text = tok.decode([int(i) for i in w])
        out.append(dict(prompt=prompt, written=text, tokens=int(len(w)), cpu_seconds=round(time.process_time() - t0, 2)))
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
        for s, v in keep.items():
            getattr(m, s)[...] = v
        del ids
    if a.out:
        Path(a.out).write_text(json.dumps(dict(state=a.state, tokens_read=a.read, temperature=a.temperature, seed=a.seed, samples=out), ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
