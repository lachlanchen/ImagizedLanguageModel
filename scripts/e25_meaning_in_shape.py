"""E25 (references/meaning_image_protocol.md): does the meaning part of a
character's shape agree with its meaning image, learned from use by counting?

Writes references/evidence/e25_meaning_in_shape/result.json.
"""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm import meaning_image as mi  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e25_meaning_in_shape"
K, LAM, ALPHA, SEED, BOOT = 10, 1.0, 0.5, 20261130, 2000


def gains(nbr, labels):
    """Per-character log2 q/u for the label, from the votes of its neighbours."""
    total = Counter(labels)
    n_classes, m = len(total) + 1, len(labels)
    out, hit = np.zeros(m), np.zeros(m, bool)
    for i in range(m):
        y = labels[i]
        u = (total[y] - 1 + ALPHA) / (m - 1 + ALPHA * n_classes)
        votes = Counter(labels[j] for j in nbr[i])
        out[i] = np.log2((votes[y] + LAM * u) / (K + LAM) / u)
        hit[i] = votes.most_common(1)[0][0] == y
    return out, hit


def summary(g, hit, rng):
    b = g[rng.integers(0, len(g), (BOOT, len(g)))].mean(1)
    return dict(bits=float(g.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), neighbour_vote_accuracy=float(hit.mean()))


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    index = {c: i for i, c in enumerate(omega)}
    train = np.load(Z / "train.npy").astype(np.int64)
    img, has, anchor, counts = mi.images(train, len(omega))
    rows = [json.loads(line) for line in gzip.open(ROOT / "data/etym/build/zh_characters.jsonl.gz", "rt", encoding="utf-8")]
    chars, sem, phon = [], [], []
    for r in rows:
        f = r.get("formation") or {}
        i = index.get(r["char"], -1)
        if i >= 0 and has[i] and f.get("semantic") and f.get("phonetic"):
            chars.append(i)
            sem.append(f["semantic"])
            phon.append(f["phonetic"])
    chars = np.array(chars)
    X = mi.unit(img[chars])
    rng = np.random.default_rng(SEED)

    def neighbours(x):
        s = x @ x.T
        np.fill_diagonal(s, -np.inf)
        return np.argpartition(-s, K, axis=1)[:, :K]

    nbr, nbr_shuffled = neighbours(X), neighbours(X[rng.permutation(len(X))])
    res = dict(protocol="references/meaning_image_protocol.md", anchors=mi.ANCHORS, window=mi.WINDOW, min_count=mi.MIN_COUNT, k=K,
               characters_with_image=int(has.sum()), characters_tested=int(len(chars)),
               labels=dict(semantic=len(set(sem)), phonetic=len(set(phon))))
    per = {}
    for name, lab in (("semantic", sem), ("phonetic", phon)):
        g, hit = gains(nbr, lab)
        per[name] = g
        res[name] = summary(g, hit, rng)
        res[name]["majority_label_share"] = float(Counter(lab).most_common(1)[0][1] / len(lab))
        gs, hs = gains(nbr_shuffled, lab)
        res[name + "_shuffled_images"] = summary(gs, hs, rng)
    d = per["semantic"] - per["phonetic"]
    b = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    res["semantic_minus_phonetic"] = dict(mean=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
    res["decision_shape_meaning_agrees_with_use"] = bool(res["semantic"]["lo"] > 0 and res["semantic"]["lo"] > res["phonetic"]["hi"])
    # examples for the record: nearest meaning images of a few characters
    ex = {}
    pos = {int(c): k for k, c in enumerate(chars)}
    for c in "河鐵說病鳥":
        if index.get(c, -1) in pos:
            ex[c] = "".join(omega[chars[j]] for j in nbr[pos[index[c]]])
    res["nearest_meaning_images"] = ex
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / "meaning_images.npz", images=img[has].astype(np.float16), chars=np.flatnonzero(has).astype(np.int32),
                        anchors=anchor.astype(np.int32), layout=mi.layout(img, anchor).astype(np.int16))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "protocol"}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
