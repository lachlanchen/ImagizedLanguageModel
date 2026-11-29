"""E12c (references/ilm_first_principles_protocol.md): read two characters per
position. Windows of 66 characters: 32 input pairs from characters 0..63,
targets characters 2..65. Test windows end where G's do, so both models score
the same targets (G's windows 1..4095; window 0 has no preceding character).
Writes references/evidence/e12_zh/chunk.json and models/e4_zh/C2/.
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
from ilm.visual_lm.zh_glyph import CTX, ChunkBody  # noqa: E402
from summarize_e4 import BINS, boot  # noqa: E402
from train_zh_glyph import BATCH, LR, SEED, STEPS, THREADS, WARMUP, load  # noqa: E402

EVID = ROOT / "references/evidence/e12_zh"
MODELS = ROOT / "models/e4_zh/C2"
LN2 = math.log(2)


def windows(stream, starts):
    return torch.stack([stream[s - 1 : s + CTX + 1] for s in starts])  # 66 characters


def step_logits(model, w):
    pairs = w[:, :CTX].reshape(w.shape[0], CTX // 2, 2)
    tgt = w[:, 2:].reshape(w.shape[0], CTX // 2, 2)
    l1, l2 = model(pairs, tgt[..., 0])
    return l1, l2, tgt


@torch.no_grad()
def evaluate(model, d):
    model.eval()
    test = torch.from_numpy(d["test"].astype(np.int64))
    n_win = (len(test) - 1) // CTX
    starts = [k * CTX for k in range(1, n_win)]
    out = []
    for b in range(0, len(starts), BATCH):
        w = windows(test, starts[b : b + BATCH])
        l1, l2, tgt = step_logits(model, w)
        lq1 = torch.log_softmax(l1, -1).gather(-1, tgt[..., :1]).squeeze(-1)
        lq2 = torch.log_softmax(l2, -1).gather(-1, tgt[..., 1:]).squeeze(-1)
        out.append(torch.stack([lq1, lq2], -1).reshape(w.shape[0], -1))
    model.train()
    return (torch.cat(out).reshape(-1).numpy() / -LN2).astype(np.float64)


def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / "chunk.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    model = ChunkBody(d["glyphs"])
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    starts_all = [k * CTX for k in range(1, n_win)]
    order = np.random.default_rng(SEED).permutation(len(starts_all))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        idx = order[((step - 1) * BATCH) % len(order) : ((step - 1) * BATCH) % len(order) + BATCH]
        w = windows(train, [starts_all[i] for i in idx])
        l1, l2, tgt = step_logits(model, w)
        n = l1.shape[-1]
        loss = 0.5 * (torch.nn.functional.cross_entropy(l1.reshape(-1, n), tgt[..., 0].reshape(-1))
                      + torch.nn.functional.cross_entropy(l2.reshape(-1, n), tgt[..., 1].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            log.append(dict(step=step, loss_bits=loss.item() / LN2, seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    train_seconds = time.time() - t0
    bits = evaluate(model, d)
    # the same targets from G: windows 1..4095
    g = np.load(ROOT / "references/evidence/e4_zh/G_final_targets.npz")["bits"].astype(np.float64)[CTX:]
    y = d["test"][1:][CTX:]
    art = d["test_article"][1:][CTX:]
    cnt = d["counts"][y]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    np.savez_compressed(EVID / "chunk_final_targets.npz", bits=bits.astype(np.float32))
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("img", "causal"))},
              MODELS / "weights.safetensors")
    res = dict(protocol="references/ilm_first_principles_protocol.md", steps=STEPS, train_seconds=round(train_seconds, 1),
               parameters=sum(p.numel() for p in model.parameters()), body_positions_per_character=0.5,
               bpc={k: float(bits[m].mean()) for k, m in masks.items()}, bpc_G_same_targets={k: float(g[m].mean()) for k, m in masks.items()},
               chunk_minus_G={k: boot(bits - g, art, m) for k, m in masks.items()}, log=log)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main()
