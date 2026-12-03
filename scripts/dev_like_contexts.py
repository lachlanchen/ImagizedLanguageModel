#!/usr/bin/env python3
"""Development, not a registered test: counted views over contexts that are alike.

The learner counts what followed a context it has met. Where the context is new it falls back to a shorter one, and
there a trained network is far ahead of it (E85's development comparison: five sixths of the learner's gap is at
targets that no earlier pair of the passage gives away). A network treats a context it has not met like the contexts
it resembles. This script gives the counting learner a notion of resemblance without changing how it learns: a sign
far enough back is known not by its identity but by a few bits of where its vector lies (the sign of its inner
product with a few random directions), in several independent ways, and the learner counts on that as on any context.
Two signs with like vectors share most of their cells; a context whose third sign back is new at that place is then
not new to all of the views.

The vectors are the company vectors the learner's code is built from (first 6.5 million tokens), so nothing looks
ahead. The stream is MiniMind's tokens, the learner the counted views of E64 (no field), tables of 2^22 cells.

    nice -n 19 python3 -W ignore scripts/dev_like_contexts.py base 24
    arms: base; s3 (the third sign back by its bits, the two before the target exact), s2 (the second back, the last
    exact), s23, s234 (and the fourth back with the three nearer exact), h3 and h23 (the same places known by the first
    six turns of the learner's tree, one hard class), i3 (bits of the image of the last three signs together),
    s23w (s23 with eight bits a code), s23m (s23 with eight codes)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer_next as mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402

OUT = ROOT / "data/dev/like"
BITS = 22


def codes(ids, vectors, places, bits, seed):
    """For every position the bits of the image of the signs standing at `places` back: one random direction a bit,
    a different block of it for each place (so the image knows which sign stood where)."""
    rng = np.random.default_rng(seed)
    n, d = vectors.shape
    z = np.zeros((len(ids), bits), np.float32)
    for back in places:
        proj = (vectors @ rng.standard_normal((d, bits))).astype(np.float32)  # every sign's inner product with this place's directions
        z[back:] += proj[ids[:-back]]
    code = np.zeros(len(ids), np.int64)
    for b in range(bits):
        code |= (z[:, b] > 0).astype(np.int64) << b
    code[: max(places)] = 0
    return code


def soft(place, exact, codes_n=4, bits=6):
    return [dict(places=(place,), bits=bits, seed=1000 * place + g, back=exact) for g in range(codes_n)]


ARMS = dict(
    base=dict(),
    s3=dict(aux=soft(3, (1, 2))),
    s2=dict(aux=soft(2, (1,))),
    s23=dict(aux=soft(3, (1, 2)) + soft(2, (1,))),
    s234=dict(aux=soft(3, (1, 2)) + soft(2, (1,)) + soft(4, (1, 2, 3))),
    s23w=dict(aux=soft(3, (1, 2), bits=8) + soft(2, (1,), bits=8)),
    s23m=dict(aux=soft(3, (1, 2), codes_n=8) + soft(2, (1,), codes_n=8)),
    h3=dict(classes=[((1, 0), (2, 0), (3, 6))]),
    h23=dict(classes=[((1, 0), (2, 0), (3, 6)), ((1, 0), (2, 6))]),
    i3=dict(aux=[dict(places=(1, 2, 3), bits=14, seed=7000 + g, back=()) for g in range(4)]),
)


def main(arm, log2):
    n_tok = 1 << log2
    OUT.mkdir(parents=True, exist_ok=True)
    ids, first, n, line_end = e69.stream("tok")
    ids = ids[:n_tok]
    counts = np.bincount(first, minlength=n)
    vectors = mixer.neighbour_vectors(first, n)
    S = e64.CHINESE
    A = ARMS[arm]
    spec = A.get("aux", [])
    aux = None
    if spec:
        aux = np.zeros((n_tok, len(spec)), np.int64)
        for c, s in enumerate(spec):
            aux[:, c] = codes(ids, vectors, s["places"], s["bits"], s["seed"])
    table = mixer.views(**dict(S["views"], classes=A.get("classes", ()), aux=[((c,), 0, s["back"]) for c, s in enumerate(spec)]))
    m = mixer.Mixer(mixer.tree_by_likeness(counts, vectors), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS))
    got = np.zeros(n_tok, np.float32)
    step = min(1 << 20, n_tok)
    t0 = time.process_time()
    for a in range(0, n_tok, step):
        got[a : a + step] = m.read(ids, a, a + step, aux=aux)
        print(json.dumps(dict(arm=arm, signs=a + step, bits=round(float(got[a : a + step].mean()), 4), cpu=round(time.process_time() - t0))), flush=True)
    np.save(OUT / f"{arm}_{log2}.npy", got)
    res = dict(arm=arm, tokens=n_tok, views=int(table["offs"].shape[0]), bits_all=round(float(got.mean()), 4), bits_second_half=round(float(got[n_tok // 2 :].mean()), 4), cpu_seconds=round(time.process_time() - t0))
    base = OUT / f"base_{log2}.npy"
    if arm != "base" and base.exists():
        d = (got.astype(np.float64) - np.load(base).astype(np.float64))[n_tok // 2 :]
        blocks = d.reshape(-1, 1 << 14).mean(1)
        res.update(minus_base_second_half=round(float(d.mean()), 4), se=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4))
    print(json.dumps(res), flush=True)
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24)
