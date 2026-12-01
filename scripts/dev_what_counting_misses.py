"""Development (not a registered test): where a trained network is ahead of the view mixer.

On a development slice of MiniMind's text, MiniMind's released 26M model and the view mixer
(`ilm/mixer.py`, one pass over 8.4 million characters of the same file, then the slice; set `PAGE = []`
for the mixer without its passage views, which is how the first table was made) each
give every token a number of bits. The tokens are sorted into kinds (how far into the passage,
whether the token already stands earlier in the passage, what it is made of, how sure the mixer
was) and the gap between the two learners is split among the kinds. Also: what one fixed share
of the two gives, and what taking the better of the two at each token would give.

    python3 scripts/dev_what_counting_misses.py [characters]
Writes references/evidence/minimind_baseline/what_counting_misses.json.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm import mixer  # noqa: E402

M = ROOT / "data/minimind"
OUT = ROOT / "references/evidence/minimind_baseline/what_counting_misses.json"
SKIPS = [(2,), (3,), (2, 3), (1, 3)]
PAGE = [(0, ()), (0, (1,)), (0, (1, 2))]  # views that count within the passage being read


def network_bits(text, window=512):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kept = M / f"dev_network_bits_{len(text)}.npz"  # MiniMind's bits for this slice are kept: they do not change
    if kept.exists():
        z = np.load(kept)
        return z["ids"], z["off"], z["bits"], z["place"]

    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    bos, bits = tok.bos_token_id, np.zeros(len(ids))
    with torch.no_grad():
        for s in range(0, len(ids), window):
            piece = ids[s : s + window]
            logp = torch.log_softmax(model(torch.tensor([[bos] + piece])).logits[0].double(), -1)
            bits[s : s + len(piece)] = -logp[torch.arange(len(piece)), torch.tensor(piece)].numpy() / math.log(2)
    np.savez_compressed(kept, ids=np.asarray(ids), off=np.asarray(off), bits=bits, place=np.arange(len(ids)) % window)
    return np.asarray(ids), np.asarray(off), bits, np.arange(len(ids)) % window


def mixer_bits(train, text):
    vocab = sorted(set(train))
    index = {c: i + 1 for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    tr, he = enc(train), enc(text)
    n = len(vocab) + 1
    counts = np.bincount(tr, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    ids = np.concatenate([tr, he])
    rank = np.empty(n, np.int64)
    rank[np.argsort(-counts, kind="stable")] = np.arange(n)
    table = mixer.views(orders=(1, 2, 3, 4, 5), skips=SKIPS, recent=8, recent_with_last=8, page=PAGE, stretch=PAGE)
    m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=vocab.index("\n") + 1, stretch_len=4096, bits=24, high=2, match_min=4)
    bits = m.read(ids)
    return bits[len(tr):].astype(np.float64), rank[he]


def main():
    torch.set_num_threads(2)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 131072
    train = (M / "train.txt").read_text(encoding="utf-8")
    text = (M / "dev.txt").read_text(encoding="utf-8")[:N]
    t0 = time.time()
    ids, off, bn, place = network_bits(text)
    t1 = time.time()
    bc, rank = mixer_bits(train, text)
    t2 = time.time()
    # every character belongs to the token that covers it; a character no token covers goes to the token after it
    owner = np.full(len(text), -1, np.int64)
    for k, (a, b) in enumerate(off):
        owner[a:b] = k
    for i in range(len(text) - 2, -1, -1):
        if owner[i] < 0:
            owner[i] = owner[i + 1]
    owner[owner < 0] = len(ids) - 1
    bm = np.bincount(owner, weights=bc, minlength=len(ids))
    chars = np.bincount(owner, minlength=len(ids)).astype(np.float64)
    total = float(chars.sum())
    line_start = np.zeros(len(text), np.int64)
    last = 0
    for i, c in enumerate(text):
        line_start[i] = last
        if c == "\n":
            last = i + 1
    first = np.array([a for a, _ in off])
    into = first - line_start[np.minimum(first, len(text) - 1)]
    strings = [text[a:b] for a, b in off]
    seen_before = np.array([len(s) > 0 and text.find(s, line_start[min(a, len(text) - 1)], a) >= 0 for s, (a, _) in zip(strings, off)])

    def made_of(s, a):
        if not s.strip():
            return "space or line end"
        if all(not ch.isalnum() for ch in s):
            return "punctuation"
        if all(ord(ch) < 0x2E80 for ch in s):
            return "Latin letters or digits"
        r = rank[a : a + len(s)]
        return "Chinese, all among the 200 commonest characters" if (r < 200).all() else "Chinese, with a less common character"

    stuff = np.array([made_of(s, a) for s, (a, _) in zip(strings, off)])
    per_char = bm / np.maximum(chars, 1)

    def split(name, keys, labels):
        rows = []
        for lab in labels:
            m = keys == lab
            if m.sum() == 0:
                continue
            rows.append(dict(kind=str(lab), share_of_characters=float(chars[m].sum() / total), mixer_bits_per_character=float(bm[m].sum() / chars[m].sum()), network_bits_per_character=float(bn[m].sum() / chars[m].sum()),
                             gap_in_bits_per_character_of_the_whole_text=float((bm[m].sum() - bn[m].sum()) / total)))
        return dict(by=name, rows=rows)

    bucket = lambda v, edges, names: np.array(names)[np.searchsorted(edges, v, side="right")]
    tables = [
        split("characters into the passage", bucket(into, [16, 64, 256], ["0 to 15", "16 to 63", "64 to 255", "256 and more"]), ["0 to 15", "16 to 63", "64 to 255", "256 and more"]),
        split("tokens into MiniMind's window of 512", bucket(place, [16, 64, 256], ["0 to 15", "16 to 63", "64 to 255", "256 to 511"]), ["0 to 15", "16 to 63", "64 to 255", "256 to 511"]),
        split("whether the token stands earlier in the passage", np.where(seen_before, "stands earlier", "new to the passage"), ["stands earlier", "new to the passage"]),
        split("what the token is made of", stuff, ["Chinese, all among the 200 commonest characters", "Chinese, with a less common character", "punctuation", "Latin letters or digits", "space or line end"]),
        split("how sure the mixer was (its bits per character on the token)", bucket(per_char, [0.5, 2, 5, 9], ["under 0.5", "0.5 to 2", "2 to 5", "5 to 9", "9 and more"]), ["under 0.5", "0.5 to 2", "2 to 5", "5 to 9", "9 and more"]),
    ]
    pm, pn = 2.0 ** (-bm), 2.0 ** (-bn)
    shares = {str(a): float(-np.log2(a * pm + (1 - a) * pn).sum() / total) for a in (0.05, 0.1, 0.2, 0.3, 0.5)}
    res = dict(text="data/minimind/dev.txt", characters=len(text), tokens=int(len(ids)), mixer_bits_per_character=float(bm.sum() / total), network_bits_per_character=float(bn.sum() / total),
               joined_with_one_share_of_the_mixer=shares, better_of_the_two_at_each_token=float(np.minimum(bm, bn).sum() / total),
               share_of_tokens_where_the_mixer_is_better=float((bm < bn).mean()), tables=tables, seconds=dict(network=round(t1 - t0), mixer=round(t2 - t1)),
               note="MiniMind was trained on the whole file, this slice included, and on about fifty times more of it than the mixer read; each of MiniMind's windows of 512 tokens starts afresh")
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "tables"}, indent=1, ensure_ascii=False))
    for t in tables:
        print("\n" + t["by"])
        for r in t["rows"]:
            print(f"  {r['kind']:<50} {100 * r['share_of_characters']:5.1f}%  mixer {r['mixer_bits_per_character']:6.3f}  network {r['network_bits_per_character']:6.3f}  gap {r['gap_in_bits_per_character_of_the_whole_text']:+.3f}")


if __name__ == "__main__":
    main()
