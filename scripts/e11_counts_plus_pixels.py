"""E11 (references/zh_counts_plus_pixels_protocol.md): a character Kneser-Ney
memory mixed with each frozen E4 model.

Steps (each cached):
  dev    : the first 2^18 + 1 characters of training-pool articles after the
           article in which the 2^23 training stream ends (not counted, not fit).
  scores : each frozen arm's target bits on the dev and test windows.
  memory : modified-KN order 4 over the training stream (ids shifted by 2 so
           PAD/BOS stay reserved), with a uniform floor eps over Omega.
  grid   : lambda in {0.1..0.9} and eps in {1e-6..1e-3} chosen on dev.
Writes references/evidence/e11_zh/summary.json.
Usage: python3 scripts/e11_counts_plus_pixels.py [arms...]   (default T G GT)
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from prepare_zh_glyph import N_TEST, N_TRAIN, SHARD, is_test  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402
from train_zh_glyph import BATCH, CTX, build, load  # noqa: E402

DATA = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e11_zh"
MODELS = ROOT / "models/e4_zh"
LAMBDAS = [round(0.1 * k, 1) for k in range(1, 10)]
EPS = [1e-6, 1e-5, 1e-4, 1e-3]
LN2 = math.log(2)


def dev_stream(omega_index):
    path = DATA / "dev.npy"
    if path.exists():
        return np.load(path)
    n_tr, dev, n_dev, cut_passed = 0, [], 0, False
    for batch in pq.ParquetFile(SHARD).iter_batches(batch_size=256, columns=["id", "text"]):
        for r in batch.to_pylist():
            if is_test(r["id"]):
                continue
            t = r["text"] + "\n"
            if n_tr <= N_TRAIN:  # still inside (or ending inside) the training stream
                n_tr += len(t)
                continue
            dev.append(t)
            n_dev += len(t)
            if n_dev > N_TEST:
                s = "".join(dev)[: N_TEST + 1]
                ids = np.array([omega_index.get(c, 0) for c in s], np.int32)
                np.save(path, ids)
                return ids
    raise SystemExit("not enough dev text")


@torch.no_grad()
def arm_bits(arm, meta, d, stream):
    model, row = build(arm, meta, d)
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(MODELS / arm / "weights.safetensors")), strict=False)
    model.eval()
    s = torch.from_numpy(stream.astype(np.int64))
    n_win = (len(s) - 1) // CTX
    out = []
    for b in range(0, n_win, BATCH):
        w = torch.stack([s[k * CTX : k * CTX + CTX + 1] for k in range(b, min(n_win, b + BATCH))])
        logits = model(row[w[:, :-1]])
        logq = model.lex.logq_omega(logits.reshape(-1, logits.shape[-1]))
        out.append(logq.gather(1, w[:, 1:].reshape(-1)[:, None]).squeeze(1))
    return (torch.cat(out).numpy() / -LN2).astype(np.float64)


def kn_probs(memory, stream, n_omega):
    """q_KN(y | up to 3 previous characters in the same 64-character window), ids shifted by 2."""
    n_win = (len(stream) - 1) // CTX
    ctx, y = [], []
    for k in range(n_win):
        w = stream[k * CTX : k * CTX + CTX + 1].astype(np.int64) + 2
        for j in range(1, CTX + 1):
            c = w[max(0, j - 3) : j]
            ctx.append(np.r_[np.full(3 - len(c), BOS), c])
            y.append(w[j])
    ctx, y = np.array(ctx), np.array(y)
    return memory.prob(ctx, y)


def main(arms):
    torch.set_num_threads(3)
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    omega = meta["omega"]
    n_omega = len(omega)
    dev = dev_stream({c: i for i, c in enumerate(omega)})
    test = d["test"]
    # the memory
    t0 = time.time()
    mem = RunMemory.build([d["train"].astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
    build_seconds = time.time() - t0
    p_dev, p_test = kn_probs(mem, dev, n_omega), kn_probs(mem, test, n_omega)
    # arm scores
    scores = {}
    for a in arms:
        cache = DATA / f"e11_bits_{a}.npz"
        if cache.exists():
            z = np.load(cache)
            scores[a] = (z["dev"], z["test"])
        else:
            scores[a] = (arm_bits(a, meta, d, dev), arm_bits(a, meta, d, test))
            np.savez_compressed(cache, dev=scores[a][0], test=scores[a][1])
    # choose eps for KN alone, then lambda (and eps) per arm, on dev
    def kn_q(p, eps):
        return (1 - eps) * p + eps / n_omega

    def bits(q):
        return -np.log2(np.maximum(q, 1e-300))

    best_eps = min(EPS, key=lambda e: bits(kn_q(p_dev, e)).mean())
    choice = {"KN": dict(eps=best_eps, dev_bpc=float(bits(kn_q(p_dev, best_eps)).mean()))}
    test_bits = {"KN": bits(kn_q(p_test, best_eps))}
    for a in arms:
        qa_dev, qa_test = 2.0 ** -scores[a][0], 2.0 ** -scores[a][1]
        grid = [(lam, e, bits(lam * kn_q(p_dev, e) + (1 - lam) * qa_dev).mean()) for lam in LAMBDAS for e in EPS]
        lam, e, bd = min(grid, key=lambda g: g[2])
        choice[f"KN+{a}"] = dict(lam=lam, eps=e, dev_bpc=float(bd))
        test_bits[f"KN+{a}"] = bits(lam * kn_q(p_test, e) + (1 - lam) * qa_test)
        test_bits[a] = scores[a][1]
    y = test[1:]
    cnt = d["counts"][y]
    art = d["test_article"][1:]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    res = dict(protocol="references/zh_counts_plus_pixels_protocol.md", arms=arms, build_seconds=round(build_seconds, 1),
               dev_sha256=hashlib.sha256(dev.tobytes()).hexdigest(), memory_bytes=mem.model_nbytes(),
               discounts={str(k): v for k, v in mem.discounts.items()}, choice=choice,
               bpc={k: {b: float(v[m].mean()) for b, m in masks.items()} for k, v in test_bits.items()},
               train_seconds={a: json.loads((ROOT / f"references/evidence/e4_zh/{a}.json").read_text())["train_seconds"] for a in arms},
               paired={})
    pairs = [("KN+G", "KN+T"), ("KN+G", "T"), ("KN+T", "T"), ("KN+G", "G")]
    if "GT" in arms:
        pairs += [("KN+GT", "KN+T"), ("KN+GT", "KN+G"), ("KN+GT", "GT")]
    for a, b in pairs:
        res["paired"][f"{a} - {b}"] = {name: boot(test_bits[a] - test_bits[b], art, m) for name, m in masks.items()}
    p = res["paired"].get("KN+G - KN+T")
    if p:
        res["decision_counts_plus_pixels_better"] = bool(p["all"]["hi"] < 0 and p["0"]["mean"] < 0 and p["1-9"]["mean"] < 0)
    (EVID / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "paired"}, indent=1))
    for k, v in res["paired"].items():
        print(k, " ".join(f"{b}: {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]" for b, s in v.items() if s))


if __name__ == "__main__":
    main(sys.argv[1:] or ["T", "G"])
