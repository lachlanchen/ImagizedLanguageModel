"""Registered decision for E13 part 2 (references/cuneiform_protocol.md): the glyph lexicon G against
the table T on Sumerian cuneiform, with the E4 recipe. Reads the frozen per-arm results, the final
per-target bits and the saved weights; writes references/evidence/e13_cuneiform/summary.json:
learning curves, bits by training count, paired tablet-bootstrap differences, and the k-NN (k = 10,
cosine, leave-one-out) sign-family accuracy of each lexicon's sign vectors against the base rate.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_zh_glyph as tz  # noqa: E402
from e12_forms_and_structure import knn_radical  # noqa: E402
from summarize_e4 import BINS, CHECK, boot  # noqa: E402

tz.DATA = ROOT / "data/cuneiform"
EVID = ROOT / "references/evidence/e13_cuneiform"
MODELS = ROOT / "models/e13_cuneiform"


@torch.no_grad()
def main():
    meta, d = tz.load()
    fam = np.load(tz.DATA / "family.npy").astype(np.int64)
    y, tablet = d["test"][1:], d["test_article"][1:]
    cnt = d["counts"][y]
    res = {a: json.loads((EVID / f"{a}.json").read_text()) for a in ("T", "G")}
    fin = {a: np.load(EVID / f"{a}_final_targets.npz")["bits"].astype(np.float64) for a in res}
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    out = dict(protocol="references/cuneiform_protocol.md", parameters={a: dict(total=r["parameters"], lexicon=r["lexicon_parameters"]) for a, r in res.items()},
               curves={a: [[r["checkpoints"][str(s)]["targets_seen"], r["checkpoints"][str(s)]["all"], r["checkpoints"][str(s)]["train_cpu_seconds"]] for s in CHECK] for a, r in res.items()},
               final={a: {k: (v if not isinstance(v, dict) else dict(bits=v["bpc"], n=v["n"])) for k, v in r["checkpoints"]["4096"].items() if k in ("all", "0", "1-9", "10-99", "100-999", ">=1000")} for a, r in res.items()},
               G_minus_T={name: boot(fin["G"] - fin["T"], tablet, m) for name, m in masks.items()})
    sizes = np.bincount(fam)
    cand = np.flatnonzero((fam > 0) & (sizes[fam] >= 2))  # signs whose family has at least two members in the event space
    seen = cand[d["counts"][cand] > 0]
    knn = dict(candidates=int(len(cand)), candidates_seen_in_training=int(len(seen)), families=int(len(np.unique(fam[cand]))),
               base_rate=float(np.bincount(fam[cand]).max() / len(cand)), base_rate_seen=float(np.bincount(fam[seen]).max() / len(seen)))
    for arm in ("T", "G"):
        model, row = tz.build(arm, meta, d)
        model.load_state_dict(load_file(str(MODELS / arm / "weights.safetensors")), strict=False)
        model.eval()
        E = model.lex()[:, :-1].numpy()
        if arm == "T":
            E = model.lex.rows[:, :-1].detach().numpy()[row.numpy()]  # signs not in training share one row
            knn["T_on_seen"] = knn_radical(E[seen], fam[seen])
        else:
            knn["G"] = knn_radical(E[cand], fam[cand])
            knn["G_on_seen"] = knn_radical(E[seen], fam[seen])
    out["knn_family"] = knn
    up = lambda b: out["G_minus_T"][b]["hi"] if out["G_minus_T"][b] else None
    out["predictions"] = dict(G_better_on_unseen=bool(up("0") is not None and up("0") < 0), G_better_on_rare=bool(up("1-9") is not None and up("1-9") < 0),
                              G_worse_on_frequent=bool(out["G_minus_T"][">=1000"]["lo"] > 0), G_family_above_T_and_base=bool(knn["G_on_seen"] > knn["T_on_seen"] and knn["G"] > knn["base_rate"]))
    out["decision"] = dict(e4_pattern_holds_in_a_second_script=bool(out["predictions"]["G_better_on_unseen"] and out["predictions"]["G_better_on_rare"] and knn["G"] >= 2 * knn["base_rate"]))
    (EVID / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main()
