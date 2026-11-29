"""E3 of references/ptlm_v3_efficiency_protocol.md: a standard causal token
transformer (no count memory, no candidates) trained for a fixed CPU wall-clock
budget on the same M and T books PTLM v2 used, then scored on the same held
targets. Usage: python3 scripts/train_token_lm.py SECONDS
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ilm.visual_lm.ptlm import FIRST_TARGET, P_PAGE, S_SEG  # noqa: E402
from ilm.visual_lm.ptlm_memory import scan_text  # noqa: E402

WORK = ROOT / "data/ptlm"
EVID = ROOT / "references/evidence/ptlm_efficiency"
WIN = P_PAGE + S_SEG
SEED, BATCH, LR, THREADS = 20261129, 32, 1e-3, 3


def windows():
    cache = WORK / "lm_windows.npy"
    if cache.exists():
        return np.load(cache)
    words = json.loads((WORK / "vocab.json").read_text())
    index = {w: i for i, w in enumerate(words)}
    receipt = json.loads((ROOT / "references/evidence/ptlm_v1/data.json").read_text())
    wanted = {b["index"] for b in receipt["books"]["memory"] + receipt["books"]["tilt"]}
    out, i = [], 0
    for batch in pq.ParquetFile(ROOT / "data/raw/passage-pointer/lambada-train.parquet").iter_batches(batch_size=32, columns=["text"]):
        for v in batch.to_pylist():
            if i in wanted:
                runs, _ = scan_text(v["text"])
                ids = np.array([index[w] for w in runs], np.int32)
                n = len(ids) // WIN
                if n:
                    out.append(ids[: n * WIN].reshape(n, WIN))
            i += 1
    w = np.concatenate(out)
    np.save(cache, w)
    return w


class TokenLM(nn.Module):
    def __init__(self, vocab, d=128, layers=4, heads=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(WIN, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.AdaptiveLogSoftmaxWithLoss(d, vocab, cutoffs=[2000, 20000], div_value=4.0)
        self.register_buffer("causal", torch.triu(torch.ones(WIN, WIN, dtype=torch.bool), 1))

    def hidden(self, x):
        L = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(L))[None]
        return self.norm(self.body(h, mask=self.causal[:L, :L], is_causal=True))


def main(budget):
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    EVID.mkdir(parents=True, exist_ok=True)
    out_path = EVID / f"transformer_{budget}s.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    data = windows()
    vocab = len(json.loads((WORK / "vocab.json").read_text()))
    model = TokenLM(vocab)
    params = sum(p.numel() for p in model.parameters())
    emb_params = model.emb.weight.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(data))
    t0, step, tokens, log = time.time(), 0, 0, []
    model.train()
    while True:
        elapsed = time.time() - t0
        if elapsed >= budget:
            break
        frac = elapsed / budget
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * frac))
        idx = order[(step * BATCH) % len(order) : (step * BATCH) % len(order) + BATCH]
        x = torch.from_numpy(data[idx].astype(np.int64))
        h = model.hidden(x[:, :-1])
        loss = model.out(h.reshape(-1, h.shape[-1]), x[:, 1:].reshape(-1)).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens += x[:, 1:].numel()
        if step % 50 == 0:
            log.append(dict(step=step, loss=loss.item(), seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    train_seconds = time.time() - t0
    # evaluation on the frozen held targets (same order as the PTLM evaluator)
    model.eval()
    ex = dict(np.load(WORK / "examples_H.npz"))
    ref = dict(np.load(ROOT / "references/evidence/ptlm_v2/teacher_forced.npz"))
    seqs = np.concatenate([ex["page"], ex["seg"]], 1).astype(np.int64)
    pos = P_PAGE + np.arange(FIRST_TARGET, S_SEG)  # target positions in the window
    lq, pred = [], []
    with torch.no_grad():
        for s in range(0, len(seqs), 8):
            x = torch.from_numpy(seqs[s : s + 8])
            h = model.hidden(x[:, :-1])[:, pos - 1]
            lp = model.out.log_prob(h.reshape(-1, h.shape[-1]))
            tgt = x[:, pos].reshape(-1)
            lq.append(lp.gather(1, tgt[:, None]).squeeze(1).numpy())
            pred.append(lp.argmax(1).numpy())
    lq, pred = np.concatenate(lq), np.concatenate(pred)
    target = ref["target"].reshape(-1)
    present = ref["present"].reshape(-1)
    assert (target == seqs[:, pos].reshape(-1)).all()
    ok = pred == target
    nonemb = params - emb_params
    res = dict(
        budget_seconds=budget, train_seconds=round(train_seconds, 1), steps=step, tokens=tokens,
        parameters=params, embedding_parameters=emb_params,
        train_flops_estimate=float(6 * nonemb * tokens + 6 * 128 * 2000 * tokens),
        exact=dict(all=int(ok.sum()), absent=int(ok[~present].sum()), present=int(ok[present].sum()),
                   rate_all=float(ok.mean())),
        logloss=dict(all=float(-lq.mean()), absent=float(-lq[~present].mean()), present=float(-lq[present].mean())),
        targets=int(len(target)), log=log,
    )
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
