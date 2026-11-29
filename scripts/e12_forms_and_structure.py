"""E12a and E12b (references/ilm_first_principles_protocol.md), frozen E4 models only.

E12a: score frozen glyph models with every character re-rendered in Noto Serif
CJK SC (zero-shot form change), and compare lexicon cosines of Simplified /
Traditional variant pairs against random pairs (AUC).
E12b: k-NN (k = 10, cosine, leave-one-out) radical accuracy of each lexicon's
character vectors, against the radical base rate.
Writes references/evidence/e12_zh/forms_structure.json.
Usage: python3 scripts/e12_forms_and_structure.py [arms...]   (default: those trained)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_zh_glyph import CELL, OTHER  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402
from train_zh_glyph import build, evaluate, load, summarize  # noqa: E402

EVID = ROOT / "references/evidence/e12_zh"
MODELS = ROOT / "models/e4_zh"
SERIF = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
CJK = (0x4E00, 0xA000)


def serif_index():
    for i in range(10):
        f = ImageFont.truetype(str(SERIF), 28, index=i)
        if f.getname()[0] == "Noto Serif CJK SC":
            return i
    raise SystemExit("serif SC face not found")


def render(chars, font):
    imgs = np.zeros((len(chars), CELL, CELL), np.uint8)
    for i, c in enumerate(chars):
        im = Image.new("L", (CELL, CELL), 0)
        d = ImageDraw.Draw(im)
        if c == "\n":
            d.line([(4, 26), (27, 26)], fill=255, width=2)
            d.line([(27, 26), (27, 8)], fill=255, width=2)
        elif c == OTHER:
            d.rectangle([5, 5, 26, 26], outline=255, width=2)
        elif c.strip():
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            d.text(((CELL - (r - l)) / 2 - l, (CELL - (b - t)) / 2 - t), c, font=font, fill=255)
        imgs[i] = np.asarray(im)
    return imgs


def restore(arm, meta, d):
    model, row = build(arm, meta, d)
    model.load_state_dict(load_file(str(MODELS / arm / "weights.safetensors")), strict=False)
    model.eval()
    return model, row


def variant_pairs(omega):
    index = {c: i for i, c in enumerate(omega)}
    pairs = set()
    for line in (ROOT / "data/raw/zh/unihan/Unihan_Variants.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or parts[1] not in ("kTraditionalVariant", "kSimplifiedVariant"):
            continue
        a = chr(int(parts[0][2:], 16))
        for v in parts[2].split():
            b = chr(int(v[2:].split("<")[0], 16))
            if a != b and a in index and b in index and CJK[0] <= ord(a) < CJK[1] and CJK[0] <= ord(b) < CJK[1]:
                pairs.add(tuple(sorted((index[a], index[b]))))
    return sorted(pairs)


def auc(pos, neg):
    s = np.r_[pos, neg]
    lab = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[lab].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def knn_radical(vecs, labels, k=10):
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-12)
    correct = 0
    for s in range(0, len(v), 2048):
        sim = v[s : s + 2048] @ v.T
        for i in range(sim.shape[0]):
            sim[i, s + i] = -np.inf
        nn = np.argpartition(-sim, k, axis=1)[:, :k]
        for i in range(nn.shape[0]):
            vals, cnts = np.unique(labels[nn[i]], return_counts=True)
            correct += int(vals[cnts.argmax()] == labels[s + i])
    return correct / len(v)


@torch.no_grad()
def main(arms):
    torch.set_num_threads(3)
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    omega = meta["omega"]
    rad = d["radical"].astype(np.int64)
    serif = render(omega, ImageFont.truetype(str(SERIF), 28, index=serif_index()))
    y = d["test"][1:]
    art = d["test_article"][1:]
    cnt = d["counts"][y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    res = dict(protocol="references/ilm_first_principles_protocol.md", font="Noto Serif CJK SC Regular", forms={}, variants={}, knn={})
    pairs = variant_pairs(omega)
    rng = np.random.default_rng(20261129)
    cjk = np.flatnonzero([CJK[0] <= ord(c) < CJK[1] if len(c) == 1 else False for c in omega])
    rand = rng.choice(cjk, size=(10000, 2))
    rand = rand[rand[:, 0] != rand[:, 1]]
    lab_idx = cjk[rad[cjk] > 0]
    seen = d["counts"] > 0
    base_rate = float(np.bincount(rad[lab_idx]).max() / len(lab_idx))
    res["knn"]["base_rate_all"] = base_rate
    seen_idx = lab_idx[seen[lab_idx]]
    res["knn"]["base_rate_seen"] = float(np.bincount(rad[seen_idx]).max() / len(seen_idx))
    for arm in arms:
        model, row = restore(arm, meta, d)
        E = model.lex()[:, :-1].numpy()
        if arm in ("G", "GT"):
            frozen = np.load(ROOT / f"references/evidence/e4_zh/{arm}_final_targets.npz")["bits"]
            orig = model.lex.img.clone()
            model.lex.img = torch.from_numpy(serif).float().div(255).unsqueeze(1)
            bits, rbits = evaluate(model, row, d, arm)
            model.lex.img = orig
            s = summarize(bits, rbits, d)
            res["forms"][arm] = dict(serif=s, training_face_all=float(frozen.mean()),
                                     serif_minus_face={k: boot(bits - frozen, art, m) for k, m in masks.items()})
        if arm == "T":
            vec_rows = model.lex.rows[:, :-1].detach().numpy()
            E = vec_rows[row.numpy()]  # unseen characters share the UNK row
        cos = lambda i, j: float(E[i] @ E[j] / (np.linalg.norm(E[i]) * np.linalg.norm(E[j]) + 1e-12))
        pos = np.array([cos(a, b) for a, b in pairs])
        neg = np.array([cos(a, b) for a, b in rand])
        res["variants"][arm] = dict(pairs=len(pairs), auc=auc(pos, neg), mean_pair=float(pos.mean()), mean_random=float(neg.mean()))
        idx = seen_idx if arm == "T" else lab_idx
        res["knn"][arm] = dict(n=int(len(idx)), accuracy=knn_radical(E[idx], rad[idx]))
        if arm != "T":
            res["knn"][f"{arm}_on_seen"] = dict(n=int(len(seen_idx)), accuracy=knn_radical(E[seen_idx], rad[seen_idx]))
        print(arm, json.dumps({k: res[k].get(arm) for k in ("variants", "knn")}), flush=True)
    (EVID / "forms_structure.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "forms"}, indent=1, ensure_ascii=False))
    for arm, f in res["forms"].items():
        print(arm, "serif all %.3f vs face %.3f" % (f["serif"]["all"], f["training_face_all"]),
              {k: round(v["mean"], 3) for k, v in f["serif_minus_face"].items() if v})


if __name__ == "__main__":
    trained = [a for a in ("T", "G", "GT", "E") if (MODELS / a / "weights.safetensors").exists()]
    main(sys.argv[1:] or trained)
