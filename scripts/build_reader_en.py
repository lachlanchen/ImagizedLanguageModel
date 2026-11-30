"""Build the committed English reader: counts of orders one to four over characters
and the copy memory, from WikiText-2 (the text of E47). Packaging, not a test: the
registered numbers are in references/english_reading_result.md.

  python3 scripts/build_reader_en.py     writes models/reader_en and prints its test bits
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e47_english as e47  # noqa: E402
from ilm.reader import Reader, vocabulary  # noqa: E402


def main():
    train, dev, test = (e47.text_of(k) for k in ("train", "validation", "test"))
    vocab = vocabulary(train)
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda t: np.array([index.get(c, 0) for c in t], np.int64)
    r = Reader.build(enc(train), vocab, enc(dev), copy=True, log=lambda *_: None)
    out = ROOT / "models/reader_en"
    r.save(out)
    te = enc(test)
    feat = r._features(te)
    prob, kind = r._copy_features(te)
    res = dict(training_characters=len(train), vocabulary=len(vocab), test_characters=int(feat["kn"].size), bits_without_copy=float(e14.apply(feat, r.par, len(vocab)).mean()),
               bits=float(r._bits(feat, prob, kind).mean()), files_mb={p.name: round(p.stat().st_size / 2 ** 20, 2) for p in sorted(out.iterdir()) if p.name != "suffix_cache.npy"})
    (out / "measured.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
