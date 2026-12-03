#!/usr/bin/env python3
"""Where the network's lead over the learner of E74 is made, by what the passage has shown.

Reads the frozen per-token losses of E74's learner and of MiniMind on the held-back
slice (``references/evidence/e74_field_at_scale/slice.npz``) and the token stream
(``data/e65/tokens.raw``, on the machine that ran E65). Every token of the slice is
put in one class by what the passage it stands in has shown before it:

* new to the passage;
* met before in the passage, after the same token as now (the pair repeats), with the
  token before that also the same (the triple repeats) or not;
* met before in the passage, but never after the token it follows now (it returns in
  a new place), with that neighbour itself met before in the passage or not.

For each class: its share of the tokens, both losses, and the part of the whole gap
it carries, with 95% intervals over blocks of 4,096 tokens. Nothing is fitted and no
loss is recomputed. A passage is a line of MiniMind's file.

    python3 scripts/e74_gap_by_repetition.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence/e74_field_at_scale"
TOKENS = ROOT / "data/e65/tokens.raw"
STREAM = ROOT / "data/e65/tokens.json"
OUT = EVIDENCE / "gap_by_repetition.json"
BLOCK = 4096


def interval(x):
    """Mean of a per-token quantity with a 95% interval over blocks."""
    n = len(x) // BLOCK
    blocks = x[:n * BLOCK].reshape(n, BLOCK).mean(axis=1)
    half = 1.96 * blocks.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(x.mean()), lo=float(blocks.mean() - half), hi=float(blocks.mean() + half))


def classes(s, end):
    """Class of every token and its place in its passage."""
    n = len(s)
    place = np.zeros(n, dtype=np.int64)
    kind = np.zeros(n, dtype=np.int64)
    count, pairs, triples, p = {}, set(), set(), 0
    for i in range(n):
        t = int(s[i])
        place[i] = p
        a = int(s[i - 1]) if p >= 1 else None
        b = int(s[i - 2]) if p >= 2 else None
        if t not in count:
            kind[i] = 0
        elif a is not None and (a, t) in pairs:
            kind[i] = 1 if b is not None and (b, a, t) in triples else 2
        else:
            # the neighbour `a` has been counted once for its own occurrence just before
            kind[i] = 3 if a is not None and count[a] >= 2 else 4
        if a is not None:
            pairs.add((a, t))
            if b is not None:
                triples.add((b, a, t))
        count[t] = count.get(t, 0) + 1
        p += 1
        if t == end:
            count, pairs, triples, p = {}, set(), set(), 0
    return kind, place


NAMES = ["new to the passage",
         "met before; the triple repeats",
         "met before; the pair repeats, the triple does not",
         "returns after a token it has not followed; that token met before",
         "returns after a token it has not followed; that token new to the passage"]


def run():
    stream = json.loads(STREAM.read_text())
    z = np.load(EVIDENCE / "slice.npz")
    learner = z["e74_per_token"].astype(np.float64)
    network = z["network_per_token"].astype(np.float64)
    n = len(learner)
    tokens = np.memmap(TOKENS, dtype=np.int64, mode="r")
    assert len(tokens) == stream["tokens"]
    s = np.array(tokens[stream["slice_start"]:stream["slice_start"] + n])
    kind, place = classes(s, stream["line_end_token"])
    gap = learner - network
    whole = interval(gap)

    def row(mask):
        return dict(share_of_tokens=float(mask.mean()),
                    learner=float(learner[mask].mean()), network=float(network[mask].mean()),
                    gap=float(gap[mask].mean()),
                    bits_per_token_of_the_slice=interval(gap * mask),
                    part_of_the_gap=float((gap * mask).sum() / gap.sum()))

    by_class = {NAMES[k]: row(kind == k) for k in range(5)}
    returns = (kind == 3) | (kind == 4)
    repeats = (kind == 1) | (kind == 2)
    by_place = {}
    for lo, hi in ((0, 15), (16, 63), (64, 255), (256, None)):
        here = (place >= lo) & (place <= (hi if hi is not None else place.max()))
        name = f"{lo} to {hi}" if hi is not None else f"{lo} and beyond"
        by_place[name] = dict(new=row(here & (kind == 0)), returns=row(here & returns),
                              repeats=row(here & repeats))
    result = dict(
        inputs=dict(slice="references/evidence/e74_field_at_scale/slice.npz",
                    tokens="data/e65/tokens.raw", slice_start=stream["slice_start"]),
        tokens=n, passages=int((s == stream["line_end_token"]).sum()),
        learner_bits_per_token=float(learner.mean()), network_bits_per_token=float(network.mean()),
        gap=whole, by_class=by_class,
        new=row(kind == 0), returns_in_a_new_place=row(returns), pair_repeats=row(repeats),
        by_place_in_the_passage=by_place)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    run()
