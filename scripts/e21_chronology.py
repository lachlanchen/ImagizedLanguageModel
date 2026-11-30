"""E21 (references/chronology_from_shape_protocol.md): recover the order of the
script stages in time from pairwise shape similarity.

Writes references/evidence/e21_chronology/result.json.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data/evobc"
EVID = ROOT / "references/evidence/e21_chronology"
NAMES = ["oracle bone", "bronze", "Spring and Autumn", "Warring States", "seal", "clerical", "modern print"]
ERA_OF = [0, 1, 3, 4, 2, 5]  # EVOBC era id of each historical stage, in the reference order
SEED, BOOT = 20261130, 2000


def unit(x):
    x = x.reshape(len(x), -1).astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def blurred(cells):
    return unit(uniform_filter(cells.astype(np.float32), size=(1, 3, 3), mode="constant"))


def pair(a, b):
    s = a @ b.T
    return 0.5 * (s.max(1).mean() + s.max(0).mean())


def per_character(feats_hist, feats_modern, char, era, chars):
    """(characters, 7, 7) similarity matrices."""
    out = np.zeros((len(chars), 7, 7), np.float32)
    for k, c in enumerate(chars):
        idx = np.flatnonzero(char == c)
        sets = [feats_hist[idx[era[idx] == e]] for e in ERA_OF] + [feats_modern[c][None]]
        for i in range(7):
            out[k, i, i] = 1.0
            for j in range(i + 1, 7):
                out[k, i, j] = out[k, j, i] = pair(sets[i], sets[j])
    return out


def violations(S, order):
    v = 0
    for a, b, c in itertools.combinations(range(len(order)), 3):
        i, j, k = order[a], order[b], order[c]
        v += S[i, k] > min(S[i, j], S[j, k])
    return int(v)


def orders(n):
    return [p for p in itertools.permutations(range(n)) if p[0] < p[-1]]


def seriate(M, n, rng):
    """M: (characters, n, n). Rank of the reference order, best orders, bootstrap support."""
    all_orders = orders(n)
    ref = tuple(range(n))
    S = M.mean(0)
    v = np.array([violations(S, o) for o in all_orders])
    v_ref = v[all_orders.index(ref)]
    best = [all_orders[i] for i in np.flatnonzero(v == v.min())]
    wins, adj = 0, np.zeros(n - 1)
    for _ in range(BOOT):
        Sb = M[rng.integers(0, len(M), len(M))].mean(0)
        vb = np.array([violations(Sb, o) for o in all_orders])
        if vb[all_orders.index(ref)] == vb.min() and (vb == vb.min()).sum() == 1:
            wins += 1
        ob = all_orders[int(np.argmin(vb))]
        pos = {s: i for i, s in enumerate(ob)}
        adj += np.array([abs(pos[i] - pos[i + 1]) == 1 for i in range(n - 1)])
    return dict(orders=len(all_orders), reference_violations=int(v_ref), fewest_violations=int(v.min()),
                orders_with_fewer=int((v < v_ref).sum()), orders_tied_with_reference=int((v == v_ref).sum() - 1),
                rank_ties_against=int((v <= v_ref).sum()), best_orders=[[NAMES[i] for i in o] for o in best[:6]], number_of_best=len(best),
                bootstrap_reference_is_unique_best=wins / BOOT, bootstrap_adjacent_pair_kept=(adj / BOOT).round(4).tolist())


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    cells, char, era = np.load(DATA / "cells.npy"), np.load(DATA / "char.npy").astype(np.int64), np.load(DATA / "era.npy")
    modern, ok, fold = np.load(DATA / "modern.npy"), np.load(DATA / "modern_ok.npy"), np.load(DATA / "fold.npy")
    nonempty = cells.reshape(len(cells), -1).max(1) > 0
    have = np.zeros((len(modern), 6), bool)
    have[char[nonempty], era[nonempty]] = True
    chars = np.flatnonzero(have.all(1) & ok)
    keep = nonempty & np.isin(char, chars)
    cells, char, era = cells[keep], char[keep], era[keep]
    rng = np.random.default_rng(SEED)
    res = dict(protocol="references/chronology_from_shape_protocol.md", characters=int(len(chars)), images=int(len(cells)),
               reference_order=NAMES, measures={})
    # primary: blurred pixels
    Mp = per_character(blurred(cells), blurred(modern), char, era, chars)
    # second: embeddings from the encoder that did not train on the character
    from safetensors.torch import load_file
    from train_cross_era import EraEncoder, embed

    encs = {}
    for half in (0, 1):
        encs[half] = EraEncoder().eval()
        encs[half].load_state_dict(load_file(ROOT / f"models/e17_cross_era/trained_on_half{half}.safetensors"))
    fh = np.zeros((len(cells), 128), np.float32)
    fm = np.zeros((len(modern), 128), np.float32)
    for half in (0, 1):
        m = fold[char] == half
        fh[m] = embed(encs[1 - half], cells[m]).numpy()
        mm = np.flatnonzero(fold == half)
        mm = mm[np.isin(mm, chars)]
        fm[mm] = embed(encs[1 - half], modern[mm]).numpy()
    Ml = per_character(fh, fm, char, era, chars)
    for name, M in (("blurred_pixels", Mp), ("learned_embedding", Ml)):
        res["measures"][name] = dict(similarity=M.mean(0).round(4).tolist(), seven_stages=seriate(M, 7, rng),
                                     six_historical_stages=seriate(M[:, :6, :6], 6, rng))
    p = res["measures"]["blurred_pixels"]["seven_stages"]
    res["decision"] = ("recoverable" if p["rank_ties_against"] == 1 and p["bootstrap_reference_is_unique_best"] >= 0.95
                       else "partly recoverable" if p["rank_ties_against"] <= 25 else "not a chain in these images")
    EVID.mkdir(parents=True, exist_ok=True)
    np.save(EVID / "per_character_blurred_pixels.npy", Mp.astype(np.float16))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for name, m in res["measures"].items():
        print(name)
        for row in m["similarity"]:
            print("  ", " ".join(f"{x:.3f}" for x in row))
        for k in ("seven_stages", "six_historical_stages"):
            print("  ", k, {a: b for a, b in m[k].items() if a != "best_orders"})
            print("     best:", m[k]["best_orders"][:3])
    print(res["characters"], res["images"], res["decision"])


if __name__ == "__main__":
    main()
