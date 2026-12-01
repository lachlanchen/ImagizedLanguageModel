"""Development (not a registered test): the function words of the clause so far, as a mark.

With marks of where a sentence stands (E67) the view mixer still loses most to MiniMind on commas, full stops,
closers, and on words that close a construction: 等 after a list with 、, 中 after 在, 时 after 当. What such a
closer needs is whether its opener stands earlier in the clause and is not yet answered. A mark that holds this
without naming any construction: which of the k most frequent signs have stood in the clause so far (a set,
kept as bits and emptied at every pause or sentence end). Views: the set alone and with the last sign, for
several k. MiniMind's tokens, development text; clause ends as in the hand-made marks.
    python3 scripts/dev_clause_signature.py <training tokens> [bits]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer, structure  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

M = ROOT / "data/minimind"


def signatures(ids, rank, ends, sizes=(8, 16, 32, 62)):
    """For every position and every k in `sizes`: the set of the k most frequent signs that have stood since the last clause end."""
    out = np.zeros((len(ids), len(sizes)), np.int64)
    seen = 0
    for t in range(len(ids)):
        for j, k in enumerate(sizes):
            out[t, j] = seen & ((1 << k) - 1)
        s = ids[t]
        if ends[s]:
            seen = 0
        elif rank[s] < 62:
            seen |= 1 << int(rank[s])
    return out


def main():
    from transformers import AutoTokenizer

    n_train = int(sys.argv[1])
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    n = len(tok)
    strings = [tok.decode([i]) for i in range(n)]
    train = np.load(M / "train_tokens.npy").astype(np.int64)[-n_train:]
    z = np.load(M / "dev_network_bits_131072.npz")
    held, bn = z["ids"].astype(np.int64), z["bits"]
    ids = np.concatenate([train, held])
    counts = np.bincount(train, minlength=n)
    line_end = tok("\n", add_special_tokens=False)["input_ids"][0]
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(train, n))
    ends = np.array([any(c in structure.END + structure.PAUSE for c in s) for s in strings])
    rank = np.empty(n, np.int64)
    rank[np.argsort(-np.where(ends, 0, counts), kind="stable")] = np.arange(n)  # the most frequent signs that are not clause ends
    print("the 32 most frequent:", " ".join(repr(strings[i]) for i in np.argsort(rank)[:32]), flush=True)
    aux_h, views_h = structure.hand_marks(ids, strings)
    sig = signatures(ids, rank, ends)
    c = aux_h.shape[1]
    aux = np.concatenate([aux_h, sig], axis=1)
    sets = {"given": views_h,
            "given + sets of 16": views_h + [((c + 1,), 0, ()), ((c + 1,), 0, (1,))],
            "given + sets of 8, 16, 32, 62": views_h + [((c,), 0, ()), ((c,), 0, (1,)), ((c + 1,), 0, ()), ((c + 1,), 0, (1,)), ((c + 2,), 0, (1,)), ((c + 3,), 0, (1,)), ((c + 3,), 0, ())]}
    S = e64.CHINESE
    res = {}
    for name, extra in sets.items():
        table = mixer.views(**S["views"], aux=extra)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=bits))
        got = m.read(ids, aux=aux)[len(train):].astype(np.float64)
        del m
        res[name] = got
        print(json.dumps(dict(set=name, views=int(len(table["chain"])), bits_per_character=float(got.sum() / 131072), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)
    text = [strings[i] for i in held]
    last = list(res)[-1]
    for label in ("等", "中", "时", "）", "，", "。", "的"):
        p = np.array([s == label for s in text])
        if p.sum():
            print(f"{label}  {int(p.sum()):5d} tokens  given {res['given'][p].mean():.2f}  with sets {res[last][p].mean():.2f}  network {bn[p].mean():.2f} bits per token")


if __name__ == "__main__":
    main()
