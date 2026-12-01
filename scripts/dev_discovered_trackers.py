"""Development (not a registered test): can the learner find for itself which signs structure a sentence?

`dev_structure_views.py` was told what a comma, a full stop and a bracket are. Here nothing is told. The
learner's own code by company (the tree) groups signs that keep the same company; every branch of the tree
down to a given depth is a candidate class A. For a class A three marks can be kept while reading:
how many signs since the last member of A; the sign that followed the last member of A; which member it
was. A class is worth tracking if its mark helps to foresee what kind of sign comes next. That is measured
by counting alone: on one half of a sample the kinds of next sign are counted for every (kind of last
sign, mark); on the other half the bits saved over counting by the kind of last sign alone are summed.
The best classes become views of the mixer, and the mixer is measured with them, without them, and with
the hand-made structure views.

    python3 scripts/dev_discovered_trackers.py <training tokens> [bits] [how many classes] [depth of a kind]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import dev_structure_views as hand  # noqa: E402

M = ROOT / "data/minimind"
DEPTHS, KIND, SAMPLE = (1, 2, 3, 4, 5, 6, 7, 8), 6, 1 << 20


def since_and_after(ids, member):
    """For every position: signs since the last member before it (large if none), the sign after that member (0 if it is the last sign or none), and the member."""
    T = len(ids)
    at = np.flatnonzero(member[ids])
    k = np.searchsorted(at, np.arange(T), side="left") - 1  # the last member strictly before t
    has = k >= 0
    last = np.where(has, at[np.maximum(k, 0)], 0)
    since = np.where(has, np.arange(T) - last - 1, 1 << 20)
    after = np.where(has & (since >= 1), ids[np.minimum(last + 1, T - 1)] + 1, 0)
    which = np.where(has, ids[last] + 1, 0)
    return since, after, which


def buckets(n):
    n = np.asarray(n, np.int64)
    return np.where(n < 6, n, 6 + np.minimum((np.log2(np.maximum(n, 6) - 4) * 2).astype(np.int64), 9))


def saved_bits(y, base, mark, n_y, alpha=0.5):
    """Bits per sign saved in foreseeing y by knowing `mark` as well as `base`: counted on the even places, measured on the odd."""
    def cost(ctx):
        _, c = np.unique(ctx, return_inverse=True)
        n_c = int(c.max()) + 1
        a, b = slice(0, None, 2), slice(1, None, 2)
        N = np.bincount(c[a] * n_y + y[a], minlength=n_c * n_y).reshape(n_c, n_y).astype(np.float64)
        p = (N[c[b], y[b]] + alpha) / (N[c[b]].sum(1) + alpha * n_y)
        return float(-np.log2(p).mean())
    return cost(base) - cost(base * (int(mark.max()) + 1) + mark)


def main():
    from transformers import AutoTokenizer

    n_train = int(sys.argv[1])
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    keep = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    kind_depth = int(sys.argv[4]) if len(sys.argv) > 4 else KIND
    tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
    n = len(tok)
    strings = [tok.decode([i]) for i in range(n)]
    train = np.load(M / "train_tokens.npy").astype(np.int64)[-n_train:]
    z = np.load(M / "dev_network_bits_131072.npz")
    held = z["ids"].astype(np.int64)
    ids = np.concatenate([train, held])
    counts = np.bincount(train, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(train, n))
    branch = lambda depth: np.where(tree["length"] > depth, tree["node"][:, np.minimum(depth, tree["node"].shape[1] - 1)], tree["nodes"] + np.arange(n))
    kind = branch(kind_depth)
    _, kind = np.unique(kind, return_inverse=True)
    n_kind = int(kind.max()) + 1
    # candidate classes: every branch of the tree down to depth 8 that holds between 0.2% and 25% of the text
    share = counts / counts.sum()
    cand = {}
    for d in DEPTHS:
        b = branch(d)
        for j in np.unique(b):
            member = b == j
            s = float(share[member].sum())
            if 0.002 <= s <= 0.25:
                cand[tuple(np.flatnonzero(member))] = (d, s, member)
    sample = train[:SAMPLE]
    y, base = kind[sample[1:]], kind[sample[:-1]]
    t0 = time.process_time()
    scored = []
    for members, (d, s, member) in cand.items():
        since, after, _ = since_and_after(sample, member)
        g_since = saved_bits(y, base, buckets(since[1:]), n_kind)
        g_after = saved_bits(y, base, np.where(after[1:] > 0, kind[np.maximum(after[1:] - 1, 0)] + 1, 0), n_kind)
        scored.append(dict(depth=d, share=s, size=len(members), since=g_since, after=g_after, members=members))
    print(f"{len(scored)} classes scored by counting in {time.process_time() - t0:.0f} CPU-seconds", flush=True)

    def best(key):
        out, used = [], np.zeros(n, bool)
        for c in sorted(scored, key=lambda c: -c[key]):
            m = np.zeros(n, bool)
            m[list(c["members"])] = True
            if (used & m).sum() > 0.5 * m.sum():  # mostly inside a class already kept
                continue
            out.append(c)
            used |= m
            if len(out) == keep:
                break
        return out

    chosen = dict(since=best("since"), after=best("after"))
    for key, cs in chosen.items():
        for c in cs:
            top = sorted(c["members"], key=lambda i: -counts[i])[:10]
            print(f"  {key:<5} saves {c[key]:.3f} bits  depth {c['depth']}  {100 * c['share']:.1f}% of the text  {c['size']} signs  e.g. " + " ".join(repr(strings[i]) for i in top), flush=True)
    cols, views = [], []
    for c in chosen["since"]:
        m = np.zeros(n, bool)
        m[list(c["members"])] = True
        since, _, which = since_and_after(ids, m)
        k = len(cols)
        cols += [buckets(since), which]
        views += [((k,), 0, ()), ((k,), 0, (1,)), ((k, k + 1), 0, ())]
    for c in chosen["after"]:
        m = np.zeros(n, bool)
        m[list(c["members"])] = True
        _, after, _ = since_and_after(ids, m)
        k = len(cols)
        cols += [after]
        views += [((k,), 0, (1,))]
    aux_found = np.stack(cols, axis=1)
    aux_hand = hand.marks(ids, strings)
    line_end = tok("\n", add_special_tokens=False)["input_ids"][0]
    for name, aux, extra in (("base", None, []), ("found by the learner", aux_found, views), ("hand-made", aux_hand, hand.SETS["all"])):
        table = mixer.views(**hand.BASE, aux=extra)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=line_end, bits=bits, high=2, match_min=4, stretch_len=4096)
        got = m.read(ids, aux=aux)[len(train):].astype(np.float64)
        del m
        print(json.dumps(dict(set=name, views=int(len(table["chain"])), bits_per_character=float(got.sum() / 131072), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
