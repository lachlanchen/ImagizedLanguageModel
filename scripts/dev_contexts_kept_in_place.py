"""Development, not a registered test: how many contexts a table of fixed size still holds when they return.

The candidates' part (ilm/candidates.py) keeps the followers of the last two and of the last three signs in tables of
2^22 places; a context that finds another in its place takes the place, and its predecessor's list is lost. This
script replays that policy on MiniMind's token stream without the lists: for every token of the second half of the
first 2^n tokens it asks whether the context of the last two (three) signs has been met before at all (an exact
table), and whether it is still in its place, for tables of 2^22, 2^23 and 2^24 places, with one place a context and
with two (a context is looked for in two neighbouring places, and of the two the one that has counted less gives way).

    python3 scripts/dev_contexts_kept_in_place.py 22
    python3 scripts/dev_contexts_kept_in_place.py 24      about 1.2 GB

Rows are added to references/evidence/candidates_sign_by_sign/contexts_kept_in_place.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/candidates_sign_by_sign/contexts_kept_in_place.json"


@njit(cache=True)
def kept(T, bits, two, order):
    N, n = len(T), 1 << bits
    g, c = np.zeros(n, np.uint32), np.zeros(n, np.int32)
    has = np.zeros(N, np.uint8)
    for t in range(3, N):
        x1, x2, x3 = T[t - 1], T[t - 2], T[t - 3]
        h = (np.uint64(x1) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(x2) * np.uint64(0xC2B2AE3D27D4EB4F)) >> np.uint64(20)
        if order == 3:
            h = (h * np.uint64(0x165667B19E3779F9) + np.uint64(x3) * np.uint64(0x27D4EB2F165667C5)) >> np.uint64(17)
        r = np.int64(h & np.uint64(n - 1))
        k = np.uint32((h >> np.uint64(bits)) & np.uint64(0xFFFFFFFF)) | np.uint32(1)
        if two and g[r] != k and g[r ^ 1] == k:
            r ^= 1
        if g[r] == k:
            has[t] = 1
        else:
            if two and c[r ^ 1] < c[r]:
                r ^= 1
            g[r] = k
            c[r] = 0
        c[r] += 1
    return has


@njit(cache=True)
def met(T, order):
    """Was the exact context met before (open addressing over 2^27 places)."""
    N, n = len(T), 1 << 27
    keys, has = np.zeros(n, np.int64), np.zeros(N, np.uint8)
    for t in range(3, N):
        key = np.int64(T[t - 1]) * np.int64(8192) + np.int64(T[t - 2])
        if order == 3:
            key = key * np.int64(8192) + np.int64(T[t - 3])
        key += 1
        h = np.int64((np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(37))
        while keys[h] != 0 and keys[h] != key:
            h = (h + 1) & (n - 1)
        if keys[h] == key:
            has[t] = 1
        else:
            keys[h] = key
    return has


def main(lg):
    N = 1 << lg
    T = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[:N], np.int64)
    h = N // 2
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    for order in (2, 3):
        row = dict(log2_tokens=lg, signs_in_the_context=order, met_before=round(float(met(T, order)[h:].mean()), 4))
        for bits in (22, 23, 24):
            row[f"in_its_place_2^{bits}"] = round(float(kept(T, bits, False, order)[h:].mean()), 4)
            row[f"in_one_of_two_places_2^{bits}"] = round(float(kept(T, bits, True, order)[h:].mean()), 4)
        print(json.dumps(row), flush=True)
        rows = [r for r in rows if (r["log2_tokens"], r["signs_in_the_context"]) != (lg, order)] + [row]
    OUT.write_text(json.dumps(dict(
        what="Development: share of tokens in the second half of the first 2^n tokens of MiniMind's stream whose context of the last two (three) signs was met before, and whose context is still held "
             "by a table of fixed size under the policy of ilm/candidates.py (a newcomer takes the place; with two places, the one that has counted less gives way). Not a registered test.",
        rows=sorted(rows, key=lambda r: (r["log2_tokens"], r["signs_in_the_context"]))), indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
