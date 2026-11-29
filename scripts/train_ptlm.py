"""Fit one PTLM v1 arm (aware or blind) exactly as registered.

Both arms share the initial weights (seed 20261129), the batch order, the
number of updates and the wall-clock ceiling. The blind arm reads, in place of
each window's own page, the page of a fixed donor window from another book.
Usage: python3 scripts/train_ptlm.py aware|blind [v1|v2]
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ilm.visual_lm.ptlm import PTLM, PTLM2, PTLM2Token, PTLM3, build_batch, to_torch  # noqa: E402

from ilm.visual_lm.ptlm_v4 import PTLM4  # noqa: E402  (E7)
CLASSES = {"v1": PTLM, "v2": PTLM2, "v3": PTLM3, "v2tok": PTLM2Token, "v3p": PTLM3, "v4": PTLM4, "v3m": PTLM3, "v3x": PTLM3}
MEMORY_FILE = {"v3p": "memory_pruned.npz", "v3m": "memory_mkn.npz", "v3x": "memory_x.npz"}  # E6, E9, E10
SIDE_SUFFIX = {"v3x": "_x"}  # E10: extended vocabulary side arrays
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402

WORK = ROOT / "data/ptlm"
MODELS = ROOT / "models"
SEED, EPOCHS, BATCH, LR, WD = 20261129, 2, 32, 2e-3, 0.01
CEILING = 75 * 60
THREADS = 3


def letter_cells():
    from ilm.visual_lm.passage_selector import Print

    letters = np.unpackbits(Print().letters, axis=1).reshape(52, 32, 32).astype(np.float32)
    return np.concatenate([np.zeros((1, 32, 32), np.float32), letters])


def load(version="v1"):
    memory = RunMemory.load(WORK / MEMORY_FILE.get(version, "memory.npz"))
    ex = dict(np.load(WORK / "examples_T.npz"))
    side = {k: np.load(WORK / f"{k}{SIDE_SUFFIX.get(version, '')}.npy") for k in ("log_spell", "idf", "letters", "lengths")}
    return memory, ex, side


class Batches(torch.utils.data.Dataset):
    def __init__(self, ex, memory, side, order, page_source):
        self.ex, self.memory, self.side, self.order, self.page_source = ex, memory, side, order, page_source

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        idx = self.order[i]
        b = build_batch(self.ex, idx, self.memory, self.side["log_spell"], self.side["idf"],
                        self.side["lengths"].astype(np.float64), page_source=self.page_source)
        return to_torch(b)


def main(arm, version="v1"):
    assert arm in ("aware", "blind") and version in CLASSES
    torch.set_num_threads(THREADS)
    memory, ex, side = load(version)
    n = len(ex["seg"])
    rng = np.random.default_rng(SEED)
    order = []
    for _ in range(EPOCHS):
        perm = rng.permutation(n)
        order += [perm[i : i + BATCH] for i in range(0, n - BATCH + 1, BATCH)]
    torch.manual_seed(SEED)
    model = CLASSES[version](letter_cells(), side["letters"], side["lengths"])
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total = len(order)
    warm = 30
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    loader = torch.utils.data.DataLoader(
        Batches(ex, memory, side, order, ex["donor"] if arm == "blind" else None),
        batch_size=None, shuffle=False, num_workers=1, prefetch_factor=4, persistent_workers=True)
    out = MODELS / f"ptlm_{version}" / arm
    out.mkdir(parents=True, exist_ok=True)
    log, t0, steps, exposures, in_c = [], time.time(), 0, 0, 0
    acc = dict(loss=0.0, gain=0.0, n=0)
    model.train()
    for step, b in enumerate(loader):
        if time.time() - t0 > CEILING:
            print("wall-clock ceiling reached", flush=True)
            break
        loss, o = model.loss(b)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        steps += 1
        exposures += int(b["target"].numel())
        in_c += int(o["in_c"].sum())
        with torch.no_grad():
            gain = (o["log_q_target"] - b["t_logb"])[o["in_c"]].mean().item()
        acc["loss"] += loss.item()
        acc["gain"] += gain
        acc["n"] += 1
        if steps % 25 == 0 or steps == total:
            rec = dict(step=steps, loss=acc["loss"] / acc["n"], gain_over_base=acc["gain"] / acc["n"],
                       lr=sched.get_last_lr()[0], seconds=round(time.time() - t0, 1))
            log.append(rec)
            print(json.dumps(rec), flush=True)
            acc = dict(loss=0.0, gain=0.0, n=0)
    # letters/lengths are buffers derived from the vocabulary; they are not saved
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items() if k not in ("letters", "lengths")}
    save_file(state, str(out / "weights.safetensors"))
    fit = dict(arm=arm, version=version, seed=SEED, parameters=params, planned_steps=total, steps=steps, batch=BATCH,
               epochs=EPOCHS, lr=LR, weight_decay=WD, threads=THREADS, exposures=exposures,
               exposures_in_candidates=in_c, seconds=round(time.time() - t0, 1),
               ceiling_seconds=CEILING, log=log)
    (out / "fit.json").write_text(json.dumps(fit, indent=1) + "\n")
    print(json.dumps({k: v for k, v in fit.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "v1")
