"""E5 of references/ilm_etymology_protocol.md: where does the glyph lexicon's
English advantage live? Frozen evidence only (v2 glyph vs v2 token twin).

Writes references/evidence/e5_morphology/summary.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_ptlm_efficiency import boot_mean  # noqa: E402

EV = ROOT / "references/evidence"
OUT = EV / "e5_morphology"
UNIMORPH = ROOT / "data/raw/unimorph/eng"
BINS = (("1-9", 1, 10), ("10-99", 10, 100), ("100-999", 100, 1000), ("1000-9999", 1000, 10000), (">=10000", 10000, 1 << 62))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words = json.loads((ROOT / "data/ptlm/vocab.json").read_text())
    index = {w: i for i, w in enumerate(words)}
    uni = np.load(ROOT / "data/ptlm/memory.npz")["unigram_raw"].astype(np.int64)
    count = np.zeros(len(words), np.int64)
    count[: len(uni)] = uni[: len(words)]
    # inflected form of a more frequent lemma (UniMorph English)
    inflected = np.zeros(len(words), bool)
    lemma_of = {}
    for line in UNIMORPH.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        lemma, form = parts[0].lower(), parts[1].lower()
        if lemma == form or form not in index or lemma not in index:
            continue
        f, l = index[form], index[lemma]
        if count[l] >= 10 * max(count[f], 1):
            inflected[f] = True
            lemma_of[form] = lemma
    g = dict(np.load(EV / "ptlm_v2/teacher_forced.npz"))
    t = dict(np.load(EV / "ptlm_v2tok/teacher_forced.npz"))
    assert (g["target"] == t["target"]).all()
    books = np.repeat(np.load(ROOT / "data/ptlm/examples_H.npz")["book"], 29)
    y = g["target"].reshape(-1)
    diff = (-t["lq_B"].reshape(-1)) - (-g["lq_B"].reshape(-1))  # token - glyph, nats
    ok_diff = (t["pred_B"].reshape(-1) == y).astype(float) - (g["pred_B"].reshape(-1) == y).astype(float)
    c = count[y]
    res = dict(targets=int(len(y)), unimorph_sha256=hashlib.sha256(UNIMORPH.read_bytes()).hexdigest(),
               inflected_types=int(inflected.sum()), bins={}, inflected_within_1_99={})
    for name, lo, hi in BINS:
        m = (c >= lo) & (c < hi)
        res["bins"][name] = dict(n=int(m.sum()), token_minus_glyph_nats=boot_mean(diff, books, m),
                                 token_minus_glyph_exact=boot_mean(ok_diff, books, m))
    zero = c == 0
    res["bins"]["0"] = dict(n=int(zero.sum()))
    rare = (c >= 1) & (c < 100)
    for name, m in (("inflected", rare & inflected[y]), ("not_inflected", rare & ~inflected[y])):
        res["inflected_within_1_99"][name] = dict(n=int(m.sum()), token_minus_glyph_nats=boot_mean(diff, books, m))
    res["all"] = boot_mean(diff, books)
    ex = sorted({words[i] for i in y[rare & inflected[y]]})[:40]
    res["inflected_examples"] = [[w, lemma_of[w]] for w in ex]
    (OUT / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "inflected_examples"}, indent=1))


if __name__ == "__main__":
    main()
