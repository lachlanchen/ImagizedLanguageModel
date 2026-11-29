"""E7 endpoint 2 (references/ptlm_v4_gate_protocol.md): how well the trained
pointer gate separates present from absent targets, as an AUC, on the same 192
held prefixes (5,568 targets) as the v3 gradient diagnostic.
Usage: python3 scripts/gate_auc.py v3 v4   -> references/evidence/ptlm_v4/gate_auc.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
versions = sys.argv[1:] or ["v3", "v4"]
sys.argv = sys.argv[:1] + [versions[0]]
from scripts.evaluate_ptlm import Side, batch_for, load_model, sync_buffers  # noqa: E402
from ilm.visual_lm.ptlm import to_torch  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def main():
    torch.set_num_threads(3)
    side = Side()
    memory = RunMemory.load(ROOT / "data/ptlm/memory.npz")
    ex = dict(np.load(ROOT / "data/ptlm/examples_H.npz"))
    out = {}
    for v in versions:
        model = load_model("aware", side, v)
        sync_buffers(model, side)
        g, pres = [], []
        with torch.no_grad():
            for s in range(0, 192, 48):
                tb = to_torch(batch_for(ex, np.arange(s, s + 48), memory, side))
                g.append(model(tb)["gamma"].numpy().reshape(-1))
                pres.append(tb["present"].numpy().reshape(-1))
        g, pres = np.concatenate(g), np.concatenate(pres).astype(bool)
        out[v] = dict(auc=auc(g, pres), gamma_present=float(g[pres].mean()), gamma_absent=float(g[~pres].mean()), n=int(len(g)))
        print(v, out[v])
    dst = ROOT / "references/evidence/ptlm_v4/gate_auc.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
