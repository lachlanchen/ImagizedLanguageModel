"""E15 (references/ilm_u_protocol.md): a multiplicative neural correction on the
frozen E14 count system, exact over all 22,298 characters.
    q(y) proportional to b(y) exp(<h, e(y)> + beta(y))
Arms: KT (table lexicon) and KG (glyph lexicon). 1,024 updates of 32 windows,
evaluated after 256, 512 and 1,024 updates. Training CPU-seconds include the
construction of the base for every batch and exclude evaluation.
Usage: python3 scripts/train_zh_hybrid.py KT|KG
Writes references/evidence/e15_zh/{arm}.json and models/e15_zh/{arm}/.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from summarize_e4 import BINS  # noqa: E402
from train_zh_glyph import BATCH, CTX, LR, SEED, THREADS, WARMUP, build, load  # noqa: E402

EVID = ROOT / "references/evidence/e15_zh"
MODELS = ROOT / "models/e15_zh"
STEPS, CHECK = 1024, (256, 512, 1024)
LEX = {"KT": "T", "KG": "G"}
LN2 = math.log(2)


def log_q(model, row, B, w, arm):
    """Log-probabilities over the lexicon rows, and the base aggregated to rows."""
    logits = model(row[w[:, :-1]])
    logits = logits.reshape(-1, logits.shape[-1])
    Bt = torch.from_numpy(B)
    if arm == "KT":  # seen characters have a row each; unseen ones share the unknown row
        Bt = torch.zeros(len(Bt), logits.shape[-1]).index_add_(1, row, Bt)
    return torch.log_softmax(torch.log(Bt.clamp_min(1e-30)) + logits, -1), Bt


@torch.no_grad()
def evaluate(model, row, base, d, arm):
    model.eval()
    test = d["test"].astype(np.int64)
    n_win = (len(test) - 1) // CTX
    out = []
    for s in range(0, n_win, BATCH):
        W = np.stack([test[k * CTX : k * CTX + CTX + 1] for k in range(s, min(n_win, s + BATCH))])
        B = base.dense(W)
        w = torch.from_numpy(W)
        lq, Brow = log_q(model, row, B, w, arm)
        y = w[:, 1:].reshape(-1)
        ly = lq.gather(1, row[y][:, None]).squeeze(1)
        if arm == "KT":  # an unseen target takes its share of the unknown row, in proportion to the base
            unk = row[y] == (lq.shape[1] - 1)
            share = torch.from_numpy(B)[torch.arange(len(y)), y] / Brow[:, -1].clamp_min(1e-30)
            ly = ly + torch.where(unk, share.clamp_min(1e-30).log(), torch.zeros_like(ly))
        out.append(ly)
    model.train()
    return (torch.cat(out).numpy() / -LN2).astype(np.float64)


def by_bin(bits, d):
    cnt = d["counts"][d["test"][1:][: len(bits)]]
    out = {"all": float(bits.mean())}
    for name, lo, hi in BINS:
        m = (cnt >= lo) & (cnt < hi)
        out[name] = float(bits[m].mean()) if m.any() else None
    return out


def main(arm):
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / f"{arm}.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    n_omega = len(meta["omega"])
    e14 = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())
    mem = RunMemory.build([d["train"].astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
    base = CountBase(mem, n_omega, e14["systems"]["full"])
    model, row = build(LEX[arm], meta, d)
    train = d["train"].astype(np.int64)
    n_win = (len(train) - 1) // CTX
    order = np.random.default_rng(SEED).permutation(n_win)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, checks, cpu, wall = [], {}, 0.0, 0.0
    # the machine restarts without notice: keep the exact training state every 32 updates
    ck, start = ROOT / f"data/zh_glyph/hybrid_{arm}_ckpt.pt", 0
    if ck.exists():
        state = torch.load(ck, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        log, checks, cpu, wall, start = state["log"], state["checks"], state["cpu"], state["wall"], state["step"]
        print(json.dumps({"resumed_at": start}), flush=True)
    c0, t0 = time.process_time(), time.time()
    for step in range(start + 1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        idx = order[(step - 1) * BATCH : step * BATCH]
        W = np.stack([train[k * CTX : k * CTX + CTX + 1] for k in idx])
        w = torch.from_numpy(W)
        lq, _ = log_q(model, row, base.dense(W), w, arm)
        loss = torch.nn.functional.nll_loss(lq, row[w[:, 1:].reshape(-1)])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 32 == 0:
            log.append(dict(step=step, loss_bits=loss.item() / LN2))
            print(json.dumps(log[-1]), flush=True)
        if step in CHECK:
            cpu += time.process_time() - c0
            wall += time.time() - t0
            bits = evaluate(model, row, base, d, arm)
            checks[step] = dict(updates=step, targets_seen=step * BATCH * CTX, train_cpu_seconds=round(cpu, 1),
                                train_wall_seconds=round(wall, 1), bits=by_bin(bits, d))
            print(json.dumps({"checkpoint": step, "all_bpc": checks[step]["bits"]["all"], "train_cpu_seconds": round(cpu, 1)}), flush=True)
            np.savez_compressed(EVID / f"{arm}_targets_{step}.npz", bits=bits.astype(np.float32))
            c0, t0 = time.process_time(), time.time()
        if step % 32 == 0:
            cpu += time.process_time() - c0
            wall += time.time() - t0
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), log=log, checks=checks,
                            cpu=cpu, wall=wall, step=step), str(ck) + ".tmp")
            Path(str(ck) + ".tmp").replace(ck)
            c0, t0 = time.process_time(), time.time()
    (MODELS / arm).mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items()
               if not k.endswith(("img", "causal", "row", "unseen", "seen"))}, MODELS / arm / "weights.safetensors")
    res = dict(protocol="references/ilm_u_protocol.md", arm=arm, parameters=sum(p.numel() for p in model.parameters()),
               lexicon_parameters=sum(p.numel() for p in model.lex.parameters()),
               base=dict(system="E14 full", bits=e14["bits"]["full"]["all"], cpu_seconds=e14["cpu_seconds"]["total"]),
               checkpoints=checks, log=log)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
