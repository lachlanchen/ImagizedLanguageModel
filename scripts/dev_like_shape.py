"""Development, not a registered test: views of a blurred sign for Chinese characters, with the codes cut from each
character's company in the training text, from its printed picture, or from both. Chinese Wikipedia as in E64 (the
learner of counted views; 2^23 training characters), scored on the validation split (data/zh_glyph/dev.npy), learning
while it reads, after one pass over the training text. The test split is not read.

    python3 -W ignore scripts/dev_like_shape.py <arm> [log2 of cells in a view, default 22]

    base        E64's views
    company     sixteen more: eight codes of 3..6 bits of the company vector, at the third and the second sign back
    shape       the same with the codes cut from the 32 by 32 picture (its 64 main directions)
    both        eight codes of each (thirty-two views)
    company16   sixteen codes of the company vector (thirty-two views): what more codes of one kind give
    parts       codes from the picture's quadrants (four codes of 4 bits for each quadrant's own main directions)
    random      the control: eight codes of 3..6 bits cut from vectors that say nothing about the characters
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

OUT = ROOT / "data/dev/like_shape"
WIDTHS = [3, 4, 5, 6, 3, 4, 5, 6]
PLACES = [(3, (1, 2)), (2, (1,))]


def quadrant_vectors(path, n, k=16):
    """For each quadrant of the 32 by 32 picture, its k main directions: a character is like another in a corner."""
    G = np.load(path)[:n].astype(np.float64) / 255.0
    out = []
    for a in (0, 16):
        for b in (0, 16):
            Q = G[:, a : a + 16, b : b + 16].reshape(n, -1)
            Q = Q - Q.mean(0)
            U, S, _ = np.linalg.svd(Q, full_matrices=False)
            V = U[:, :k] * S[:k]
            out.append(V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9))
    return out


def main(arm, bits=22):
    OUT.mkdir(parents=True, exist_ok=True)
    D = e64.wikipedia()
    tr, n = D["train"], D["n"]
    dev = np.load(ROOT / "data/zh_glyph/dev.npy").astype(np.int64)
    ids = np.concatenate([tr, dev])
    counts = np.bincount(tr, minlength=n)
    company = mixer.neighbour_vectors(tr, n)
    codes = None
    if arm == "company":
        codes = mixer.like_codes(company, 8, WIDTHS)
    elif arm == "company16":
        codes = np.concatenate([mixer.like_codes(company, 8, WIDTHS), mixer.like_codes(company, 8, WIDTHS, seed=1)])
    elif arm == "shape":
        codes = mixer.like_codes(e64.shape_vectors(D["glyphs"], n), 8, WIDTHS, seed=2)
    elif arm == "both":
        codes = np.concatenate([mixer.like_codes(company, 8, WIDTHS), mixer.like_codes(e64.shape_vectors(D["glyphs"], n), 8, WIDTHS, seed=2)])
    elif arm == "parts":
        codes = np.concatenate([mixer.like_codes(q, 2, [4, 4], seed=3 + i) for i, q in enumerate(quadrant_vectors(D["glyphs"], n))])
    elif arm == "company_parts":
        codes = np.concatenate([mixer.like_codes(company, 8, WIDTHS)] + [mixer.like_codes(q, 2, [4, 4], seed=3 + i) for i, q in enumerate(quadrant_vectors(D["glyphs"], n))])
    elif arm == "random":  # the control: codes that are random partitions of the characters (what coarseness alone gives)
        codes = mixer.like_codes(np.random.default_rng(99).standard_normal((n, 64)), 8, WIDTHS, seed=4)
    else:
        assert arm == "base"
    like = [] if codes is None else [(c, place, back) for place, back in PLACES for c in range(len(codes))]
    table = mixer.views(**dict(D["set"]["views"], like=like))
    t0 = time.process_time()
    m = mixer.Mixer(mixer.tree_by_likeness(counts, company), table, content=mixer.content_signs(counts), page_sign=D["page_sign"], like=codes, **dict(D["set"]["model"], bits=bits))
    first = m.read(ids, 0, len(tr))
    got = m.read(ids, len(tr), len(ids))
    cpu = time.process_time() - t0
    np.save(OUT / f"{arm}_{bits}.npy", got.astype(np.float32))
    row = dict(arm=arm, cells_log2=bits, views=int(len(table["chain"])), training_text=round(float(first.mean()), 4), last_million_of_training=round(float(first[-(1 << 20):].mean()), 4), validation=round(float(got.mean()), 4), cpu_seconds=round(cpu))
    b = OUT / f"base_{bits}.npy"
    if arm != "base" and b.exists():
        d = got.astype(np.float64) - np.load(b)
        iv = e64.interval(e64.blocks(d), e64.blocks(np.ones(len(d))))
        row.update(minus_base=round(iv["mean"], 4), interval=[round(iv["lo"], 4), round(iv["hi"], 4)])
        seen = counts[dev]  # how often the training text showed the character being predicted
        third = counts[np.concatenate([[0, 0, 0], dev[:-3]])]  # and the character three back, the one the view blurs
        for name, key in (("by_count_of_the_character_predicted", seen), ("by_count_of_the_character_three_back", third)):
            row[name] = {f"{lo}-{hi}": [int(((key >= lo) & (key < hi)).sum()), round(float(d[(key >= lo) & (key < hi)].mean()), 4)] for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, 10000), (10000, 10**9)) if ((key >= lo) & (key < hi)).any()}
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
