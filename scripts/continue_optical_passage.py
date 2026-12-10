"""Continue supervision of the released optical reader with a frozen encoder."""
from pathlib import Path
import json
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from scripts.answer_optical_passage_qa import RELEASE, PARENT, load, sha
from scripts.evaluate_optical_passage_qa import evaluate
from scripts.train_optical_passage_qa import VisualCorpus, WORK, corpus
from scripts.train_span_choice import gpu_owner


MODEL = RELEASE.parent / "optical_passage_continued"
OUT = Path("references/evidence/optical_passage_continued")
SEED = 20261222


def fit():
    if (MODEL / "reader.safetensors").exists():
        raise FileExistsError(MODEL)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net, encoder = load("cuda")
    net.train().requires_grad_(True)
    data = corpus()
    rows = [row for row in data["rows"] if row[0] == "train"]
    start = time.monotonic()
    bank = VisualCorpus(net, encoder, data["pages"], rows, "cuda")
    torch.cuda.synchronize()
    prep = time.monotonic() - start
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000, eta_min=0.00005)
    batch = torch.arange(48, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(3000):
        x, _, targets = bank.batch(rng.integers(len(rows), size=48))
        logits, trims = net(*x)
        left, right, dl, dr = targets.T
        loss = (F.cross_entropy(logits[:, :, 0], left) + F.cross_entropy(logits[:, :, 1], right)
                + 0.35 * F.cross_entropy(trims[batch, left, 0], dl)
                + 0.35 * F.cross_entropy(trims[batch, right, 1], dr))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(step + 1, float(loss.detach()), flush=True)
            if torch.cuda.max_memory_allocated() > 8 * 2**30:
                raise RuntimeError("GPU allocation exceeded")
    torch.cuda.synchronize()
    meta = dict(seed=SEED, updates=3000, presentations=144000,
                train_questions=len(rows), preprocessing_s=prep, fit_s=time.monotonic()-start,
                allocated_bytes=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name(),
                initial_reader=sha(RELEASE/"reader.safetensors"), optical_parent=sha(PARENT),
                trainable=sum(p.numel() for p in net.parameters()),
                frozen_optical=sum(p.numel() for p in encoder.parameters()),
                training_corpus=sha(WORK/"corpus.json"))
    MODEL.mkdir(parents=True, exist_ok=True)
    weights = MODEL / "reader.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}, str(weights))
    meta["sha256"] = sha(weights)
    (MODEL/"weights.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta, flush=True)


if __name__ == "__main__":
    with gpu_owner():
        fit()
        OUT.mkdir(parents=True, exist_ok=True)
        _, _, groups = evaluate(MODEL, OUT)
        print(groups, flush=True)
