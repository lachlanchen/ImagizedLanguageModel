"""Development (not a registered test): the meaning of a passage superposed from what its signs look like. On Chinese
Wikipedia (8.4 million training characters, then the 262,144 development characters, learning throughout), the view mixer
with E64's settings for Chinese and small tables (2^20 cells a view), against the same with the passage superposed
(`bag=16`), and with each content character of the passage also speaking for its family (`bag_family`):
    shapeD     the family is the branch at depth D of a code by glyph shape (the 32 by 32 pictures, as in E64)
    companyD   the branch at depth D of the code by company (the code the learner itself uses), for comparison
    python3 scripts/dev_passage_family.py plain bag shape8 shape11 company8 ...
Results are appended to data/dev/passage_family.jsonl.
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
import e64_view_mixer as e64  # noqa: E402

Z = ROOT / "data/zh_glyph"


def family(tree, depth):
    """For every sign the branch of the tree at the given depth (a sign whose path is shorter is a family of its own)."""
    n = len(tree["length"])
    out = np.zeros(n, np.int64)
    for c in range(n):
        out[c] = tree["node"][c, depth] if tree["length"][c] > depth else tree["nodes"] + c
    return out


def main():
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    tr, dv = np.load(Z / "train.npy").astype(np.int64), np.load(Z / "dev.npy").astype(np.int64)
    ids = np.concatenate([tr, dv])
    counts = np.bincount(tr, minlength=n)
    os_ = __import__("os")
    os_.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    company = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    shape = None
    S = e64.CHINESE
    for arm in sys.argv[1:]:
        extra = {} if arm == "plain" else dict(bag=16, bag_bits=22)
        if arm.startswith("shape"):
            if shape is None:
                shape = mixer.tree_by_likeness(counts, e64.shape_vectors(Z / "glyphs.npy", n))
            extra["bag_family"] = family(shape, int(arm[5:]))
        elif arm.startswith("company"):
            extra["bag_family"] = family(company, int(arm[7:]))
        t0 = time.process_time()
        m = mixer.Mixer(company, mixer.views(**S["views"]), content=mixer.content_signs(counts), page_sign=omega.index("\n"), **dict(S["model"], bits=20), **extra)
        m.read(ids, 0, len(tr))
        got = m.read(ids, len(tr), len(ids))
        rec = dict(arm=arm, families=int(len(np.unique(extra["bag_family"]))) if "bag_family" in extra else 0, bits_per_character=round(float(got.mean()), 4), cpu_seconds=round(time.process_time() - t0, 1))
        np.save(ROOT / f"data/dev/passage_family_{arm}.npy", got.astype(np.float32))
        print(json.dumps(rec), flush=True)
        with open(ROOT / "data/dev/passage_family.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
