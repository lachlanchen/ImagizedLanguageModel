"""Train and evaluate one E4 arm (references/ilm_etymology_protocol.md).

Usage: python3 scripts/train_zh_glyph.py T|G|GT|E [--steps N]  (--steps only for timing probes)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ilm.visual_lm.zh_glyph import CTX, Body, EtymLex, GlyphLex, TableLex, etym_keys  # noqa: E402

DATA = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e4_zh"
MODELS = ROOT / "models/e4_zh"
SEED, BATCH, LR, WARMUP, STEPS, THREADS = 20261129, 32, 1e-3, 200, 4096, 3
CHECKPOINTS = (128, 256, 512, 1024, 2048, 4096)
BINS = (("0", 0, 1), ("1-9", 1, 10), ("10-99", 10, 100), ("100-999", 100, 1000), (">=1000", 1000, 1 << 62))
LN2 = math.log(2)


def load():
    meta = json.loads((DATA / "omega.json").read_text())
    d = {k: np.load(DATA / f"{k}.npy") for k in ("train", "test", "test_article", "glyphs", "counts", "radical")}
    return meta, d


def build(arm, meta, d):
    seen = d["counts"] > 0
    if arm == "T":
        lex = TableLex(seen)
        row = lex.row.numpy()
    elif arm == "G":
        lex, row = GlyphLex(d["glyphs"]), np.arange(len(seen))
    elif arm == "GT":
        lex, row = GlyphLex(d["glyphs"], seen=seen), np.arange(len(seen))
    elif arm == "E":
        keys, n_keys = etym_keys(meta["omega"], meta["ops"], meta["comps"], d["radical"])
        lex, row = EtymLex(keys, n_keys), np.arange(len(seen))
    else:
        raise SystemExit(f"unknown arm {arm}")
    return Body(lex), torch.from_numpy(row.astype(np.int64))


@torch.no_grad()
def evaluate(model, row, d, arm):
    model.eval()
    test = torch.from_numpy(d["test"].astype(np.int64))
    rad = torch.from_numpy(d["radical"].astype(np.int64))
    n_win = (len(test) - 1) // CTX
    lq, lr = [], []
    for s in range(0, n_win, BATCH):
        w = torch.stack([test[k * CTX : k * CTX + CTX + 1] for k in range(s, min(n_win, s + BATCH))])
        logits = model(row[w[:, :-1]])
        logits = logits.reshape(-1, logits.shape[-1])
        logq = model.lex.logq_omega(logits)  # (n, |Omega|)
        y = w[:, 1:].reshape(-1)
        lq.append(logq.gather(1, y[:, None]).squeeze(1))
        q = logq.exp()
        mass = torch.zeros(q.shape[0], 215).index_add_(1, rad, q)
        ry = rad[y]
        lr.append(torch.where(ry > 0, mass.gather(1, ry[:, None]).squeeze(1).clamp_min(1e-30).log(), torch.full_like(ry, float("nan"), dtype=torch.float)))
    model.train()
    return torch.cat(lq).numpy() / -LN2, torch.cat(lr).numpy() / -LN2  # bits


def summarize(bits, rbits, d):
    y = d["test"][1:]
    cnt = d["counts"][y]
    out = dict(all=float(bits.mean()), n=int(len(bits)))
    for name, lo, hi in BINS:
        m = (cnt >= lo) & (cnt < hi)
        r = m & ~np.isnan(rbits)
        out[name] = dict(bpc=float(bits[m].mean()) if m.any() else None, n=int(m.sum()),
                         radical=float(rbits[r].mean()) if r.any() else None, n_radical=int(r.sum()))
    r = ~np.isnan(rbits)
    out["radical_all"] = float(rbits[r].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    probe = a.steps != STEPS
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    meta, d = load()
    model, row = build(a.arm, meta, d)
    params = sum(p.numel() for p in model.parameters())
    lex_params = sum(p.numel() for p in model.lex.parameters())
    out_path = EVID / f"{a.arm}.json"
    if out_path.exists() and not probe:
        raise SystemExit("Frozen result present")
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    order = np.random.default_rng(SEED).permutation(n_win)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, evals, t0 = [], {}, time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        idx = order[(step - 1) * BATCH : step * BATCH]
        w = torch.stack([train[k * CTX : k * CTX + CTX + 1] for k in idx])
        logits = model(row[w[:, :-1]])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), row[w[:, 1:]].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or probe:
            log.append(dict(step=step, loss_bits=loss.item() / LN2, seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
        if step in CHECKPOINTS and not probe:
            te = time.time()
            bits, rbits = evaluate(model, row, d, a.arm)
            evals[step] = dict(targets_seen=step * BATCH * CTX, eval_seconds=round(time.time() - te, 1), **summarize(bits, rbits, d))
            np.savez_compressed(DATA / f"eval_{a.arm}_{step}.npz", bits=bits.astype(np.float32), rbits=rbits.astype(np.float32))
            print(json.dumps({"checkpoint": step, "all_bpc": evals[step]["all"]}), flush=True)
    if probe:
        return
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / f"{a.arm}_final_targets.npz", bits=bits.astype(np.float32), rbits=rbits.astype(np.float32))
    (MODELS / a.arm).mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    state = {k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("img", "causal", "row", "unseen", "seen", "flat", "offsets"))}
    save_file(state, MODELS / a.arm / "weights.safetensors")
    res = dict(arm=a.arm, parameters=params, lexicon_parameters=lex_params, body_parameters=params - lex_params,
               steps=a.steps, batch=BATCH, ctx=CTX, lr=LR, warmup=WARMUP, seed=SEED, threads=THREADS,
               train_seconds=round(time.time() - t0, 1), checkpoints=evals, log=log)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "checkpoints")}), flush=True)


if __name__ == "__main__":
    main()
