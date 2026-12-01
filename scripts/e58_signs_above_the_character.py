"""E58 (references/signs_above_the_character_protocol.md): the layer above the character
in Chinese. Neighbouring signs that stand together at least 16 times and at least 16
times as often as chance become one sign of the next layer (twice over); the count
system of E14 is built over those signs and joined, page by page, with the committed
character model: P(page) = (1 - a) P_signs + a P_characters.

Writes references/evidence/e58_signs_above_the_character/result.json and pages.npz.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm.reader import Reader  # noqa: E402

EVID = ROOT / "references/evidence/e58_signs_above_the_character"
Z = ROOT / "data/zh_glyph"
MIN_COUNT, MIN_PMI, PASSES, PAGE, SHARES, SEED, DRAWS = 16, 4.0, 2, 64, (0.3, 0.5, 0.7, 0.9), 58, 2000


def alternate(good):
    """Of each run of neighbouring pairs that may join, the first, third, ...: joined pairs must not overlap."""
    idx = np.flatnonzero(good)
    if not len(idx):
        return idx
    start = np.r_[True, np.diff(idx) > 1]
    first = np.maximum.accumulate(np.where(start, idx, 0))
    return idx[(idx - first) % 2 == 0]


def learn_pass(stream, n_ids):
    """The pairs that become signs: codes a * n_ids + b, sorted; the new sign's number is n_ids plus its rank."""
    code = stream[:-1] * n_ids + stream[1:]
    uniq, cnt = np.unique(code, return_counts=True)
    ca = np.bincount(stream, minlength=n_ids)
    x, y = uniq // n_ids, uniq % n_ids
    return uniq[(cnt >= MIN_COUNT) & (np.log2(cnt * len(stream) / (ca[x] * ca[y])) >= MIN_PMI)]


def apply_pass(stream, n_ids, codes, barrier=None):
    """Join the pairs from left to right. barrier[i]: a page ends after position i; no sign crosses it."""
    code = stream[:-1] * n_ids + stream[1:]
    pos = np.minimum(np.searchsorted(codes, code), len(codes) - 1)
    good = codes[pos] == code
    if barrier is not None:
        good &= ~barrier[:-1]
    m = alternate(good)
    out = stream.copy()
    out[m] = n_ids + pos[m]
    keep = np.ones(len(stream), bool)
    keep[m + 1] = False
    if barrier is None:
        return out[keep], None
    nb = barrier.copy()
    nb[m] = barrier[m + 1]
    return out[keep], nb[keep]


def interval(a, b, chars, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(a), size=(draws, len(a)))
    stat = (a - b)[pick].sum(1) / (chars * len(a))
    return dict(mean=float((a - b).sum() / (chars * len(a))), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    train, dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "dev", "test"))
    train = train[: 2 ** 23 + 1]
    tables, s, n_ids, length, found = [], train.copy(), n, np.ones(n, np.int64), []
    for _ in range(PASSES):
        codes = learn_pass(s, n_ids)
        tables.append((n_ids, codes))
        length = np.concatenate([length, length[codes // n_ids] + length[codes % n_ids]])
        s, _ = apply_pass(s, n_ids, codes)
        n_ids += len(codes)
        found.append(int(len(codes)))

    def spell(u):
        for n0, codes in reversed(tables):
            if u >= n0:
                c = codes[u - n0]
                return spell(c // n0) + spell(c % n0)
        return omega[u]

    def pages(stream):
        """The signs of each page of 64 characters (the character system's targets k*64+1 .. (k+1)*64), and the page of every sign."""
        nw = (len(stream) - 1) // PAGE
        body = stream[1 : nw * PAGE + 1]
        barrier = np.zeros(len(body), bool)
        barrier[PAGE - 1 :: PAGE] = True
        u, b = body.copy(), barrier
        for n0, codes in tables:
            u, b = apply_pass(u, n0, codes, b)
        return nw, u, np.r_[0, np.cumsum(b)[:-1]]

    _, dev_u, dev_page = pages(dev)
    signs = Reader.build(s, [str(i) for i in range(n_ids)], np.r_[dev_u[:1], dev_u], copy=True, log=lambda m: print(" ", m, round(time.time() - t0), "s", flush=True))
    chars = Reader.load(ROOT / "models/reader_zh")

    def score(stream):
        nw, u, page = pages(stream)
        ids = np.r_[u[:1], u]  # the first sign once more as context, so that every sign of the first page is a target
        feat = signs._features(ids)
        prob, kind = signs._copy_features(ids)
        ub = signs._bits(feat, prob, kind).reshape(-1)
        page = page[: len(ub)]
        last = int(page[-1])  # pages before the last one touched are wholly scored
        U = np.bincount(page[page < last], weights=ub[page < last], minlength=last)
        f = chars._features(stream)
        pr, kd = chars._copy_features(stream)
        C = chars._bits(f, pr, kd).reshape(nw, PAGE).sum(1)[:last]
        inside = float(length[u[: len(ub)][page < last]][length[u[: len(ub)][page < last]] > 1].sum() / (last * PAGE))
        return U, C, inside, float(len(u) / (nw * PAGE))

    join = lambda U, C, a: np.minimum(U, C) - np.log2((1 - a) * 2.0 ** (-(U - np.minimum(U, C))) + a * 2.0 ** (-(C - np.minimum(U, C))))
    Ud, Cd, _, _ = score(dev)
    dev_table = {str(a): float(join(Ud, Cd, a).sum() / (len(Ud) * PAGE)) for a in SHARES}
    a = min(SHARES, key=lambda x: dev_table[str(x)])
    U, C, inside, per_char = score(test)
    J = join(U, C, a)
    per = lambda v: float(v.sum() / (len(v) * PAGE))
    cnt = np.bincount(s, minlength=n_ids)
    res = dict(protocol="references/signs_above_the_character_protocol.md", min_count=MIN_COUNT, min_pmi_bits=MIN_PMI, passes=PASSES, signs_found=found, signs=int(n_ids), characters_per_sign_in_training=float(len(train) / len(s)),
               most_frequent_signs=[spell(int(u)) for u in np.argsort(-cnt) if length[u] > 1][:60], share_letter_route=a, development=dict(pages=int(len(Ud)), character_system=per(Cd), sign_system=per(Ud), joined=dev_table),
               sign_system=signs.info,
               test=dict(pages=int(len(U)), characters=int(len(U) * PAGE), character_system=per(C), sign_system=per(U), joined=per(J), better_of_the_two_per_page=per(np.minimum(U, C)), pages_where_signs_better=float((U < C).mean()),
                         share_of_text_inside_signs=inside, signs_per_character=per_char),
               differences=dict(joined_minus_characters=interval(J, C, PAGE), signs_minus_characters=interval(U, C, PAGE)))
    d = res["differences"]
    gain = -d["joined_minus_characters"]["mean"]
    res["predictions"] = dict(signs_alone_worse=bool(d["signs_minus_characters"]["mean"] >= 0.3), joined_helps_a_little=bool(0.01 <= gain <= 0.06 and d["joined_minus_characters"]["hi"] < 0),
                              far_less_than_english=bool(gain < 0.376 / 5), signs_are_common=bool(inside >= 0.60))
    res["decisions"] = dict(the_character_is_the_layer_of_meaning=bool(res["predictions"]["joined_helps_a_little"] and res["predictions"]["far_less_than_english"]))
    res["seconds"] = round(time.time() - t0)
    np.savez_compressed(EVID / "pages.npz", signs=U, characters=C, joined=J)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(test=res["test"], differences=d, predictions=res["predictions"], decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    main()
