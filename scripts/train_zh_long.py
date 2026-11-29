"""E11b (references/zh_long_transformer_protocol.md): the E4 table transformer for
10 passes with cosine decay, evaluated after every pass. Compute is counted in
updates (0.2785 s per update, T's measured rate).
Writes references/evidence/e11b_zh/T_long.json and models/e4_zh/T_long/.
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
from train_zh_glyph import BATCH, CTX, LR, SEED, THREADS, WARMUP, build, evaluate, load, summarize  # noqa: E402

EVID = ROOT / "references/evidence/e11b_zh"
MODELS = ROOT / "models/e4_zh/T_long"
PASSES, SEC_PER_UPDATE, KN_SECONDS = 10, 1140.7 / 4096, 12.0
LEVELS = {"kn_alone": 6.078, "kn_plus_T": 5.988}


def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    out_path = EVID / "T_long.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    meta, d = load()
    model, row = build("T", meta, d)
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // CTX
    per_pass = n_win // BATCH
    total = PASSES * per_pass
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, passes, step, t0 = [], [], 0, time.time()
    for p in range(PASSES):
        order = np.random.default_rng(SEED + p).permutation(n_win)
        for b in range(per_pass):
            step += 1
            warm = min(1.0, step / WARMUP)
            cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g in opt.param_groups:
                g["lr"] = LR * warm * cos
            idx = order[b * BATCH : (b + 1) * BATCH]
            w = torch.stack([train[k * CTX : k * CTX + CTX + 1] for k in idx])
            logits = model(row[w[:, :-1]])
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), row[w[:, 1:]].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 200 == 0:
                log.append(dict(step=step, loss_bits=loss.item() / math.log(2), seconds=round(time.time() - t0, 1)))
                print(json.dumps(log[-1]), flush=True)
        bits, rbits = evaluate(model, row, d, "T")
        s = summarize(bits, rbits, d)
        passes.append(dict(passes=p + 1, updates=step, compute_seconds=round(step * SEC_PER_UPDATE, 1), **s))
        print(json.dumps({"pass": p + 1, "all_bpc": s["all"]}), flush=True)
        np.savez_compressed(EVID / f"pass{p + 1}_targets.npz", bits=bits.astype(np.float32), rbits=rbits.astype(np.float32))
    reached = {}
    for k, lvl in LEVELS.items():
        hit = [q for q in passes if q["all"] <= lvl]
        if hit:
            q = hit[0]
            reached[k] = dict(level=lvl, passes=q["passes"], updates=q["updates"],
                              multiplier=q["updates"] * SEC_PER_UPDATE / KN_SECONDS)
        else:
            reached[k] = dict(level=lvl, passes=None, text=f"> {total * SEC_PER_UPDATE / KN_SECONDS:.0f}x")
    MODELS.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith(("causal", "row", "unseen"))},
              MODELS / "weights.safetensors")
    res = dict(protocol="references/zh_long_transformer_protocol.md", passes=passes, reached=reached,
               sec_per_update=SEC_PER_UPDATE, kn_seconds=KN_SECONDS, total_updates=total,
               wall_seconds=round(time.time() - t0, 1), log=log)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(reached, indent=1))


if __name__ == "__main__":
    main()
