"""Backward dynamics of the trained E4 lexicons: which characters learn from an
example of another (`single_example_transfer`, `table_local`).

For real test contexts, with the body's state h fixed, it takes the exact
first-order effect of one gradient step on the lexicon's output parameters:
    Delta s = -eta * J grad_theta L     (forward-mode JVP over all of Omega)
    Delta log q(c) = Delta s(c) - sum_c' q(c') Delta s(c').
For the table T this is (q - 1_y)(|h|^2 + 1) row by row (`table_local`).
It reports, per context, the gain of characters that share the target's
Kangxi radical relative to those that do not, and a tangent-kernel cosine
matrix for 30 frequent characters of six radicals. Diagnostic only; nothing
is fitted. Writes references/evidence/e4_zh/kernel_transfer.json.
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.func import functional_call, grad, jvp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_zh_glyph import CTX, build, load  # noqa: E402

EVID = ROOT / "references/evidence/e4_zh"
MODELS = ROOT / "models/e4_zh"
N_CONTEXTS = 64
RADICALS = {9: "人", 30: "口", 64: "手", 75: "木", 85: "水", 149: "言"}


def restore(arm, meta, d):
    model, row = build(arm, meta, d)
    model.load_state_dict(load_file(str(MODELS / arm / "weights.safetensors")), strict=False)
    model.eval()
    return model, row


def png(img):
    buf = io.BytesIO()
    Image.fromarray(255 - img).resize((64, 64), Image.NEAREST).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def state(model, row, window):
    """Body output at the last input position, and the lexicon matrix."""
    E = model.lex()
    L = len(window)
    x = E[row[window][None], :-1] + model.pos(torch.arange(L))[None]
    h = model.norm(model.body(x, mask=model.causal[:L, :L], is_causal=True))[0, -1]
    return h


def main():
    torch.set_num_threads(3)
    meta, d = load()
    omega, rad, cnt = meta["omega"], d["radical"].astype(np.int64), d["counts"]
    G, rowG = restore("G", meta, d)
    T, rowT = restore("T", meta, d)
    enc = G.lex.enc
    params = {k: v.detach() for k, v in enc.named_parameters()}
    img = G.lex.img

    def logits_g(p, h):
        E = functional_call(enc, p, (img,))
        return E[:, :-1] @ h + E[:, -1]

    test = d["test"].astype(np.int64)
    rng = np.random.default_rng(20261129)
    # contexts: test positions whose target is a CJK character with a radical, seen 1-999 times
    cand = [i for i in range(CTX, len(test)) if rad[test[i]] > 0 and 1 <= cnt[test[i]] < 1000]
    picks = rng.choice(cand, size=N_CONTEXTS, replace=False)
    rows = []
    for i in sorted(picks.tolist()):
        y = int(test[i])
        window = torch.from_numpy(test[i - CTX + 1 : i])  # 63 preceding characters
        same = torch.from_numpy((rad == rad[y]) & (np.arange(len(omega)) != y))
        other = torch.from_numpy((rad > 0) & (rad != rad[y]))
        out = {}
        # glyph lexicon: exact JVP of the logit map along the negative loss gradient
        h = state(G, rowG, window)
        s = logits_g(params, h)
        q = torch.softmax(s, 0)
        gL = grad(lambda p: -torch.log_softmax(logits_g(p, h), 0)[y])(params)
        _, ds = jvp(lambda p: logits_g(p, h), (params,), ({k: -v for k, v in gL.items()},))
        dlq = ds - (q * ds).sum()
        out["G"] = dlq
        # table lexicon (table_local): Delta s_r = -(q_r - 1[r = y]) (|h|^2 + 1)
        hT = state(T, rowT, window)
        sT = T.lex.rows[:, :-1].detach() @ hT + T.lex.rows[:, -1].detach()
        qT = torch.softmax(sT, 0)
        ry = int(rowT[y])
        dsT = -(qT - torch.nn.functional.one_hot(torch.tensor(ry), len(qT)).float()) * (hT.square().sum() + 1)
        dlqT = (dsT - (qT * dsT).sum())[rowT]
        out["T"] = dlqT
        rec = dict(position=int(i), target=omega[y], radical=int(rad[y]), count=int(cnt[y]))
        for arm, v in out.items():
            scale = float(v[y])  # the target's own gain; transfer is reported relative to it
            rel = v / scale
            rec[arm] = dict(target_gain=scale,
                            same_radical_mean=float(rel[same].mean()), other_radical_mean=float(rel[other].mean()),
                            transfer=float(rel[same].mean() - rel[other].mean()),
                            top=[[omega[int(c)], float(rel[c]), int(rad[c]) == int(rad[y])]
                                 for c in torch.argsort(v, descending=True)[1:13]])
        rows.append(rec)
    tG = np.array([r["G"]["transfer"] for r in rows])
    tT = np.array([r["T"]["transfer"] for r in rows])
    # top-12 co-gainers sharing the radical, against the radical's share of Omega
    share_G = np.mean([np.mean([t[2] for t in r["G"]["top"]]) for r in rows])
    share_T = np.mean([np.mean([t[2] for t in r["T"]["top"]]) for r in rows])
    base_share = np.mean([float(((rad == r["radical"]).sum() - 1) / (rad > 0).sum()) for r in rows])
    # tangent-kernel cosine for 30 frequent characters of six radicals, averaged over 16 contexts
    chars = []
    for r_id in RADICALS:
        idx = [i for i in np.argsort(-cnt) if rad[i] == r_id and len(meta["comps"][i]) == 2 and meta["ops"][i] == "⿰"][:5]
        chars.extend(idx)
    vecs = []
    for i in sorted(picks.tolist())[:16]:
        h = state(G, rowG, torch.from_numpy(test[i - CTX + 1 : i]))
        per = []
        for c in chars:
            gc = grad(lambda p: logits_g(p, h)[c])(params)
            per.append(torch.cat([v.reshape(-1) for v in gc.values()]))
        V = torch.stack(per)
        V = V / V.norm(dim=1, keepdim=True)
        vecs.append((V @ V.T).numpy())
    Kcos = np.mean(vecs, 0)
    block = np.repeat(np.arange(len(RADICALS)), 5)
    within = Kcos[(block[:, None] == block[None]) & ~np.eye(len(chars), dtype=bool)].mean()
    across = Kcos[block[:, None] != block[None]].mean()
    res = dict(
        contexts=len(rows),
        transfer_G=dict(mean=float(tG.mean()), positive=int((tG > 0).sum())),
        transfer_T=dict(mean=float(tT.mean()), positive=int((tT > 0).sum())),
        top12_same_radical_share=dict(G=float(share_G), T=float(share_T), chance=float(base_share)),
        kernel=dict(chars=[omega[c] for c in chars], radicals=[int(rad[c]) for c in chars],
                    radical_names=[RADICALS[int(rad[c])] for c in chars],
                    cosine=np.round(Kcos, 4).tolist(), within_radical=float(within), across_radical=float(across),
                    images=[png(d["glyphs"][c]) for c in chars]),
        examples=rows[:8],
        example_images={ch: png(d["glyphs"][omega.index(ch)]) for r in rows[:8]
                        for ch in [r["target"]] + [t[0] for t in r["G"]["top"]] + [t[0] for t in r["T"]["top"]]},
    )
    (EVID / "kernel_transfer.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("examples", "kernel", "example_images")}, indent=1, ensure_ascii=False))
    print("kernel within/across", within, across)


if __name__ == "__main__":
    main()
