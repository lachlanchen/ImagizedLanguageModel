"""Development (not a registered test): where the network leads the mixer, by how much of the local context the
training text already held. For every token of the slice of MiniMind's text (E64's arrays: the token learner and
MiniMind, bits per token) the longest k <= 4 such that the k tokens before it AND the token itself stood together in
the 6.5 million training tokens (0: the token was met, but never after the token before it; -1: the token was never met),
and the longest k such that the k tokens before it stood together at all. If the lead sits where the training text
never showed the combination, what is missing is a notion of contexts that are alike; if it is as large where the
whole 5-token run was met, what is missing is the use of what stands further back.
    python3 scripts/dev_gap_by_known_context.py        the token learner of E64, which had read 6.5 million tokens
    python3 scripts/dev_gap_by_known_context.py all    the token learner of E65, which had read all 298.7 million tokens before the slice
MiniMind was trained on the whole text, the slice included, so for it no combination here is new.
"""

import sys

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "data/minimind"
OUT = ROOT / "references/evidence/minimind_baseline"
K = 4


def keys(ids, k):
    """One number for every run of k+1 tokens ending at each position (positions before k are -1)."""
    out = np.full(len(ids), -1, np.int64)
    acc = np.zeros(len(ids) - k, np.int64)
    for d in range(k + 1):
        acc = acc * 6400 + ids[d : len(ids) - k + d]
    out[k:] = acc
    return out


def met(stream, te, k, step=1 << 22):
    """For every position of te: did the run of k+1 tokens ending there stand anywhere in the stream (read in pieces)."""
    want = keys(te, k)
    uniq = np.unique(want[want >= 0])
    found = np.zeros(len(uniq), bool)
    for a in range(0, len(stream), step):
        got = keys(np.asarray(stream[max(0, a - k) : a + step], np.int64), k)
        got = got[got >= 0]
        i = np.minimum(np.searchsorted(uniq, got), len(uniq) - 1)
        found[i[uniq[i] == got]] = True
    return (want >= 0) & found[np.minimum(np.searchsorted(uniq, want), len(uniq) - 1)] & (uniq[np.minimum(np.searchsorted(uniq, want), len(uniq) - 1)] == want)


def main():
    from transformers import AutoTokenizer

    whole = len(sys.argv) > 1 and sys.argv[1] == "all"
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    text = (M / "test_own.txt").read_text(encoding="utf-8")
    te = np.asarray(tok(text, add_special_tokens=False)["input_ids"], np.int64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    if whole:
        E = ROOT / "data/e65"
        info = json.loads((E / "tokens.json").read_text())
        stream = np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")
        assert (np.asarray(stream[info["slice_start"] :]) == te).all()
        tr = stream[: info["slice_start"]]
        bm = np.load(E / "token_bits.npy", mmap_mode="r")[info["slice_start"] :].astype(np.float64)
    else:
        tr = np.load(M / "train_tokens.npy").astype(np.int64)
        bm = np.load(ROOT / "data/e64/mm_token_learner.npz")["learner"]
    assert len(te) == len(bm) == len(bn)
    fact = np.full(len(te), -1, np.int64)  # longest k with (k before, token) met in training
    ctx = np.zeros(len(te), np.int64)  # longest k with the k tokens before met in training
    for k in range(0, K + 1):
        hit = met(tr, te, k)
        fact[hit & (fact == k - 1)] = k
        prev = np.zeros(len(te), bool)  # the k+1 tokens before position t are the run of k+1 ending at t-1
        prev[1:] = hit[:-1]
        ctx[prev & (ctx == k)] = k + 1
    # was the token met earlier in its own passage
    line = tok("\n", add_special_tokens=False)["input_ids"][0]
    earlier = np.zeros(len(te), bool)
    seen_here = set()
    for i, t in enumerate(te):
        earlier[i] = int(t) in seen_here
        seen_here.add(int(t))
        if t == line:
            seen_here = set()
    gap = float(bm.sum() - bn.sum())
    row = lambda name, m: dict(kind=name, share_of_tokens=float(m.mean()), mixer_bits_per_token=float(bm[m].mean()) if m.any() else 0.0, network_bits_per_token=float(bn[m].mean()) if m.any() else 0.0,
                               share_of_the_gap=float((bm[m].sum() - bn[m].sum()) / gap))
    names = {-1: "token never met in training", 0: "token met, never after the token before it", 1: "met after the 1 token before", 2: "met after the 2 before", 3: "met after the 3 before", 4: "met after the 4 before"}
    res = dict(tokens=int(len(te)), training_tokens=int(len(tr)), mixer_bits_per_token=float(bm.mean()), network_bits_per_token=float(bn.mean()),
               by_longest_run_met_with_the_token=[row(names[k], fact == k) for k in range(-1, K + 1)],
               by_longest_context_met=[row(f"the {k} tokens before were met together" if k else "not even the token before was met", ctx == k) for k in range(0, K + 2)],
               new_combination_by_place=[row(n, m) for n, m in (("combination never met, token new to the passage", (fact <= 0) & ~earlier), ("combination never met, token met earlier in the passage", (fact <= 0) & earlier),
                                                                ("met after 1 or 2 before, new to the passage", (fact >= 1) & (fact <= 2) & ~earlier), ("met after 1 or 2 before, met earlier in the passage", (fact >= 1) & (fact <= 2) & earlier),
                                                                ("met after 3 or 4 before, new to the passage", (fact >= 3) & ~earlier), ("met after 3 or 4 before, met earlier in the passage", (fact >= 3) & earlier))])
    (OUT / ("gap_by_known_context_all_text.json" if whole else "gap_by_known_context.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for key in ("by_longest_run_met_with_the_token", "by_longest_context_met", "new_combination_by_place"):
        print(key)
        for r in res[key]:
            print(f"  {r['kind']:58s} {100 * r['share_of_tokens']:5.1f}%  mixer {r['mixer_bits_per_token']:6.2f}  network {r['network_bits_per_token']:6.2f}  gap share {100 * r['share_of_the_gap']:5.1f}%")
    print("all", round(res["mixer_bits_per_token"], 3), round(res["network_bits_per_token"], 3))


if __name__ == "__main__":
    main()
