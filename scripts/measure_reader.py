"""Packaging measurement: test bits per character of a saved reader on the 262,144
Chinese test targets, with and without its copy memory. Not a registered test."""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.reader import Reader  # noqa: E402


def main():
    r = Reader.load(sys.argv[1])
    test = np.load(ROOT / "data/zh_glyph/test.npy").astype(np.int64)
    c0 = time.process_time()
    feat = r._features(test)  # with the page-image tilt if the model has one
    out = dict(model=sys.argv[1], targets=int(feat["kn"].size), page_image=r.topic is not None, bits_without_copy=float(e14.apply(feat, r.par, len(r.vocab)).mean()))
    if r.copy is not None:
        prob, kind = r._copy_features(test)
        out.update(bits=float(r._bits(feat, prob, kind).mean()), targets_with_a_match=float((kind > 0).mean()))
    out["cpu_seconds"] = round(time.process_time() - c0, 1)
    out["files_mb"] = {p.name: round(p.stat().st_size / 2 ** 20, 2) for p in sorted(Path(sys.argv[1]).iterdir()) if p.name != "suffix_cache.npy"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
