"""E13 part 2 (references/cuneiform_protocol.md): arms T and G with the E4
recipe on Sumerian cuneiform. The 2^22-symbol stream gives 65,535 windows, so
the 4,096 x 32 windows are two passes (independent permutations, seed and
seed + 1). Usage: python3 scripts/train_cuneiform.py T|G
Writes references/evidence/e13_cuneiform/{arm}.json, models/e13_cuneiform/{arm}/.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_zh_glyph as tz  # noqa: E402

tz.DATA = ROOT / "data/cuneiform"
EVID = ROOT / "references/evidence/e13_cuneiform"
MODELS = ROOT / "models/e13_cuneiform"


def main(arm):
    torch.set_num_threads(tz.THREADS)
    torch.manual_seed(tz.SEED)
    out = EVID / f"{arm}.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    meta, d = tz.load()
    model, row = tz.build(arm, meta, d)
    train = torch.from_numpy(d["train"].astype(np.int64))
    n_win = (len(train) - 1) // tz.CTX
    order = np.concatenate([np.random.default_rng(tz.SEED + k).permutation(n_win) for k in range(3)])
    opt = torch.optim.AdamW(model.parameters(), lr=tz.LR, betas=(0.9, 0.98), weight_decay=0.01)
    log, evals, t0 = [], {}, time.time()
    cpu, c0 = 0.0, time.process_time()  # training CPU-seconds, evaluation excluded (E14 accounting)
    for step in range(1, tz.STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = tz.LR * min(1.0, step / tz.WARMUP)
        idx = order[(step - 1) * tz.BATCH : step * tz.BATCH]
        w = torch.stack([train[k * tz.CTX : k * tz.CTX + tz.CTX + 1] for k in idx])
        logits = model(row[w[:, :-1]])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), row[w[:, 1:]].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            log.append(dict(step=step, loss_bits=loss.item() / np.log(2), seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
        if step in tz.CHECKPOINTS:
            cpu += time.process_time() - c0
            bits, rbits = tz.evaluate(model, row, d, arm)
            evals[step] = dict(targets_seen=step * tz.BATCH * tz.CTX, train_cpu_seconds=round(cpu, 1), **tz.summarize(bits, rbits, d))
            print(json.dumps({"checkpoint": step, "all_bpc": evals[step]["all"], "train_cpu_seconds": round(cpu, 1)}), flush=True)
            c0 = time.process_time()
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / f"{arm}_final_targets.npz", bits=bits.astype(np.float32))
    (MODELS / arm).mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items()
               if not k.endswith(("img", "causal", "row", "unseen", "seen", "flat", "offsets"))}, MODELS / arm / "weights.safetensors")
    params = sum(p.numel() for p in model.parameters())
    res = dict(arm=arm, parameters=params, lexicon_parameters=sum(p.numel() for p in model.lex.parameters()),
               train_seconds=round(time.time() - t0, 1), checkpoints=evals, log=log)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "checkpoints")}))


if __name__ == "__main__":
    main(sys.argv[1])
