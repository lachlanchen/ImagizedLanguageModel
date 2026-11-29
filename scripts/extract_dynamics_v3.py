"""Real backward signals of the trained PTLM v3 (aware) on held books, for the
dynamics visualization. Reads frozen weights and held examples; fits nothing.

For 192 held prefixes (5,568 targets) it records, per target:
  * the trained gates gamma (pointer) and eta (induction);
  * the gradient of that target's log-loss with respect to each gate's logit,
    obtained by autograd through the real forward pass;
  * whether the target is present in the history.
It also records one worked example: the top candidates, their final
probabilities q and the tilt's backward signal q - 1[y = target]
(`tilt_loss_deriv` / `softmax_grad`). And it records the training curves of
v1, v2, v3 and the token twin.
Writes references/evidence/dynamics/v3_backward.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.argv = sys.argv[:1] + ["v3"]  # the evaluator reads its version from argv

from scripts.evaluate_ptlm import Side, batch_for, load_model, sync_buffers  # noqa: E402
from ilm.visual_lm.ptlm import FIRST_TARGET, to_torch  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402

WORK = ROOT / "data/ptlm"
OUT = ROOT / "references/evidence/dynamics"
N_PREFIX, BATCH = 192, 48


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    side = Side()
    memory = RunMemory.load(WORK / "memory.npz")
    ex = dict(np.load(WORK / "examples_H.npz"))
    model = load_model("aware", side, "v3")
    sync_buffers(model, side)
    caught = {"gate": [], "ind": []}
    def keep(name):
        def hook(module, inputs, output):
            output.retain_grad()
            caught[name].append(output)
        return hook

    model.gate.register_forward_hook(keep("gate"))
    model.ind_gate.register_forward_hook(keep("ind"))
    rec = {k: [] for k in ("gamma", "eta", "dgate", "dind", "present", "loss", "ind_k")}
    example = None
    for s in range(0, N_PREFIX, BATCH):
        idx = np.arange(s, s + BATCH)
        tb = to_torch(batch_for(ex, idx, memory, side))
        caught["gate"].clear()
        caught["ind"].clear()
        out = model(tb)
        nll = -out["log_q_target"]
        nll.sum().backward()
        dgate = sum(o.grad for o in caught["gate"]).squeeze(-1)  # dL/d(gate logit)
        dind = sum(o.grad for o in caught["ind"]).squeeze(-1)
        gamma = out["gamma"].detach()
        eta = model.extra_base(out["h"].detach(), tb)[0].detach()
        rec["gamma"].append(gamma.numpy())
        rec["eta"].append(eta.numpy())
        rec["dgate"].append(dgate.numpy())
        rec["dind"].append(dind.numpy())
        rec["present"].append(tb["present"].numpy())
        rec["loss"].append(nll.detach().numpy())
        rec["ind_k"].append(tb["ind_k"].numpy())
        if example is None:
            example = {}
            lq = out["log_q_cand"].detach()
            t_idx = tb["t_idx"]

            def describe(bi, t):
                q = lq[bi, t].exp()
                order = torch.argsort(q, descending=True)[:10]
                U = tb["U"][bi]
                tgt = int(t_idx[bi, t])
                seg = ex["seg"][idx[bi]]
                ctx = [side.words[i] for i in seg[: FIRST_TARGET + t]][-14:]
                return dict(
                    context=ctx, target=side.words[int(U[tgt])],
                    candidates=[dict(word=side.words[int(U[c])], q=float(q[c]),
                                     backward=float(q[c] - (1.0 if int(c) == tgt else 0.0)),
                                     is_target=int(c) == tgt) for c in order],
                    target_q=float(q[tgt]), target_rank=int((q > q[tgt]).sum()) + 1,
                    gamma=float(gamma[bi, t]), eta=float(eta[bi, t]),
                    dgate_logit=float(dgate[bi, t]), candidates_in_set=int(tb["valid"][bi, t].sum()))

            # (a) a content word copied from the page: present, in C, >= 5 letters, highest pointer gate
            # (b) a new content word: absent, in C, >= 5 letters, highest pointer gate (the gate's mistake)
            for key, want_present in (("copy", True), ("new", False)):
                best, best_g = None, -1.0
                for bi in range(BATCH):
                    for t in range(8, lq.shape[1]):
                        if t_idx[bi, t] < 0 or bool(tb["present"][bi, t]) != want_present:
                            continue
                        w = side.words[int(tb["U"][bi][int(t_idx[bi, t])])]
                        if len(w) >= 5 and w.isalpha() and float(gamma[bi, t]) > best_g:
                            best, best_g = (bi, t), float(gamma[bi, t])
                example[key] = describe(*best)
    r = {k: np.concatenate(v).reshape(-1) for k, v in rec.items()}
    pres = r["present"].astype(bool)
    matched = r["ind_k"] > 0

    def hist(x, lo, hi, n=40):
        h, e = np.histogram(np.clip(x, lo, hi), bins=n, range=(lo, hi))
        return dict(counts=h.tolist(), edges=e.round(5).tolist())

    # dL/dgamma = dL/dlogit / (gamma (1 - gamma)) -- report the logit gradient (what the optimiser sees)
    summary = dict(
        targets=int(len(pres)), present=int(pres.sum()), absent=int((~pres).sum()),
        gamma=dict(mean_present=float(r["gamma"][pres].mean()), mean_absent=float(r["gamma"][~pres].mean()),
                   hist=hist(r["gamma"], 0, 1)),
        eta_matched=dict(n=int(matched.sum()), mean_present=float(r["eta"][matched & pres].mean()),
                         mean_absent=float(r["eta"][matched & ~pres].mean()), hist=hist(r["eta"][matched], 0, 1)),
        gate_grad=dict(
            mean_present=float(r["dgate"][pres].mean()), mean_absent=float(r["dgate"][~pres].mean()),
            frac_open_present=float((r["dgate"][pres] < 0).mean()), frac_open_absent=float((r["dgate"][~pres] < 0).mean()),
            hist_present=hist(r["dgate"][pres], -1, 1), hist_absent=hist(r["dgate"][~pres], -1, 1),
            net=float(r["dgate"].mean())),
        ind_grad=dict(
            mean_present=float(r["dind"][matched & pres].mean()), mean_absent=float(r["dind"][matched & ~pres].mean()),
            frac_open_present=float((r["dind"][matched & pres] < 0).mean()),
            frac_open_absent=float((r["dind"][matched & ~pres] < 0).mean()),
            hist_present=hist(r["dind"][matched & pres], -1, 1), hist_absent=hist(r["dind"][matched & ~pres], -1, 1)),
        loss=dict(mean_present=float(r["loss"][pres].mean()), mean_absent=float(r["loss"][~pres].mean())),
        example=example,
    )
    curves = {}
    for v in ("v1", "v2", "v3", "v2tok"):
        fit = json.loads((ROOT / f"models/ptlm_{v}/aware/fit.json").read_text())
        curves[v] = [dict(step=e["step"], loss=round(e["loss"], 4), gain=round(e.get("gain_over_base", float("nan")), 4))
                     for e in fit["log"]]
    summary["training_curves"] = curves
    (OUT / "v3_backward.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("training_curves",)}, indent=1)[:4000])


if __name__ == "__main__":
    main()
