"""Store what the eye saw: for real handwriting and each historic stage, the mean
description (shape and pose) of every sign's training images, one prototype per sign
per kind of writing. No gradient step. Splits are those of E33, so the test images of
E39 and E40 stay unseen.

Writes models/eye_memory_zh/{memory.npz, README.md}.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e33_one_layer as e33  # noqa: E402
from ilm.eye import Eye  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402

OUT = ROOT / "models/eye_memory_zh"


def main():
    torch.set_num_threads(2)
    omega = json.loads((ROOT / "data/zh_glyph/omega.json").read_text())["omega"]
    eye = Eye(pose_weight=1.0)
    hc, hl, hr = e33.handwriting()
    tc, tl, te, tr = e33.historic(omega)
    kinds = [("handwriting", hc, hl.astype(np.int64), hr)] + [(era, tc[te == e], tl[te == e].astype(np.int64), tr[te == e]) for e, era in enumerate(ERAS)]
    shapes, poses, signs, kind_of, stats = [], [], [], [], {}
    for k, (name, cells, lab, role) in enumerate(kinds):
        idx = np.flatnonzero(role == e33.TRAIN)
        s, slot = np.unique(lab[idx], return_inverse=True)
        sums, count = torch.zeros(len(s), 518), torch.zeros(len(s), 1)
        for a in range(0, len(idx), 8192):
            sl = torch.from_numpy(slot[a : a + 8192])
            sums.index_add_(0, sl, eye.look(cells[idx[a : a + 8192]]))
            count.index_add_(0, sl, torch.ones(len(sl), 1))
        shapes.append(F.normalize(sums[:, :-6], dim=-1).numpy().astype(np.float16))
        poses.append((sums[:, -6:] / count).numpy().astype(np.float16))
        signs.append(np.array([ord(omega[i]) for i in s], np.int32))
        kind_of.append(np.full(len(s), k, np.int8))
        stats[name] = dict(training_images=int(len(idx)), signs=int(len(s)))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "memory.npz", shape=np.concatenate(shapes), pose=np.concatenate(poses), codepoint=np.concatenate(signs), kind=np.concatenate(kind_of),
                        kinds=np.array([k[0] for k in kinds]))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats), round((OUT / "memory.npz").stat().st_size / 2 ** 20, 1), "MB")


if __name__ == "__main__":
    main()
