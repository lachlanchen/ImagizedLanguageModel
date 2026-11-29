"""Controls for E12b and the E13c cross-script test
(references/ilm_first_principles_protocol.md, addendum). Frozen models only.

E12b controls: k-NN radical accuracy and Simplified/Traditional variant AUC for
raw glyph pixels and for the glyph encoder at its random initialisation, next
to the trained lexicon.
E13c: k-NN sign-family accuracy on cuneiform cells for the Chinese-trained
encoder, raw pixels and the untrained encoder.
Writes references/evidence/e12_zh/controls.json.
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
from e12_forms_and_structure import CJK, auc, knn_radical, variant_pairs  # noqa: E402
from ilm.visual_lm.zh_glyph import GlyphEncoder  # noqa: E402
from train_zh_glyph import SEED, load  # noqa: E402

EVID = ROOT / "references/evidence/e12_zh"


@torch.no_grad()
def encode(enc, glyphs):
    x = torch.from_numpy(glyphs).float().div(255).unsqueeze(1)
    return torch.cat([enc(x[i : i + 4096])[:, :-1] for i in range(0, len(x), 4096)]).numpy()


def main():
    torch.set_num_threads(2)
    meta, d = load()
    omega, rad = meta["omega"], d["radical"].astype(np.int64)
    trained = GlyphEncoder()
    state = load_file(str(ROOT / "models/e4_zh/G/weights.safetensors"))
    trained.load_state_dict({k[len("lex.enc."):]: v for k, v in state.items() if k.startswith("lex.enc.")})
    torch.manual_seed(SEED)
    untrained = GlyphEncoder()
    cjk = np.flatnonzero([len(c) == 1 and CJK[0] <= ord(c) < CJK[1] for c in omega])
    lab = cjk[rad[cjk] > 0]
    pairs = variant_pairs(omega)
    rng = np.random.default_rng(20261129)
    rand = rng.choice(cjk, size=(10000, 2))
    rand = rand[rand[:, 0] != rand[:, 1]]
    reps = dict(trained=encode(trained, d["glyphs"]), untrained=encode(untrained, d["glyphs"]),
                raw_pixels=d["glyphs"].reshape(len(omega), -1).astype(np.float32))
    res = dict(protocol="references/ilm_first_principles_protocol.md (addendum)", zh={}, cuneiform={})
    for name, E in reps.items():
        cos = lambda i, j: float(E[i] @ E[j] / (np.linalg.norm(E[i]) * np.linalg.norm(E[j]) + 1e-12))
        pos = np.array([cos(a, b) for a, b in pairs])
        neg = np.array([cos(a, b) for a, b in rand])
        res["zh"][name] = dict(knn_radical=knn_radical(E[lab], rad[lab]), variant_auc=auc(pos, neg), n=int(len(lab)))
        print("zh", name, res["zh"][name], flush=True)
    res["zh"]["base_rate"] = float(np.bincount(rad[lab]).max() / len(lab))
    # E13c: cuneiform sign families
    cg = np.load(ROOT / "data/cuneiform/glyphs.npy")
    fam = np.load(ROOT / "data/cuneiform/family.npy").astype(np.int64)
    sizes = np.bincount(fam)
    idx = np.flatnonzero((fam > 0) & (sizes[fam] >= 2))
    for name, enc in (("trained_on_chinese", trained), ("untrained", untrained), ("raw_pixels", None)):
        E = cg.reshape(len(cg), -1).astype(np.float32) if enc is None else encode(enc, cg)
        res["cuneiform"][name] = dict(knn_family=knn_radical(E[idx], fam[idx]), n=int(len(idx)))
        print("cuneiform", name, res["cuneiform"][name], flush=True)
    res["cuneiform"]["base_rate"] = float(np.bincount(fam[idx]).max() / len(idx))
    res["cuneiform"]["families_scored"] = int(len(np.unique(fam[idx])))
    (EVID / "controls.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
