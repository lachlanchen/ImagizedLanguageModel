"""Fit the registered Heji sign classifier and its count-based sequence prior."""
from collections import Counter, defaultdict
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
from scipy import sparse
import torch
from torch.nn import functional as F

from ilm.oracle_account_reader import SignNet, VIEWS, pixels
from scripts.etym import oracle_account_data as data


ROOT = data.ROOT
MODEL = ROOT / "models/oracle_account_reader"
PREP = data.PUBLIC / "preparation.json"
ROSTER = ROOT / "references/evidence/oracle_account_assessment/roster.json"
SEED = 20261205


def training_data(rows):
    positions = []
    frequencies = Counter()
    readings = defaultdict(Counter)
    pairs = Counter()
    for row in rows:
        previous = None
        for i, (cell, (label, char)) in enumerate(zip(row["cells"], row["labels"], strict=True)):
            visible = [cell[v] is not None for v in VIEWS]
            if label and any(visible):
                frequencies[label] += 1
                if char:
                    readings[label][char] += 1
                positions.append((row["start"] + i, label, visible))
            if label and previous:
                pairs[previous, label] += 1
            previous = label
    labels = sorted(frequencies)
    index = {label: i for i, label in enumerate(labels)}
    entries = [dict(id=k, frequency=frequencies[k],
                    readings=sorted(readings[k].items(), key=lambda x: (-x[1], x[0]))) for k in labels]
    links = [(index[a], index[b], n) for (a, b), n in pairs.items() if a in index and b in index]
    a, b, n = zip(*links)
    counts = sparse.csr_matrix((n, (a,b)), shape=(len(labels),len(labels)), dtype=np.int64)
    offsets, target, visible = zip(*positions)
    return np.array(offsets), np.array([index[k] for k in target]), np.array(visible), entries, counts


def jitter(batch):
    n = batch.shape[0]
    r = torch.rand((n, 4), device=batch.device)
    angle = (r[:, 0] - .5) * .16
    scale = .94 + .12 * r[:, 1]
    a, b = scale * torch.cos(angle), scale * torch.sin(angle)
    theta = torch.stack((a, -b, .10*(r[:, 2]-.5), b, a, .10*(r[:, 3]-.5)), 1).reshape(n,2,3)
    return F.grid_sample(batch, F.affine_grid(theta, batch.shape, align_corners=False), align_corners=False)


def run():
    if MODEL.exists():
        raise FileExistsError(MODEL)
    prep_sha = "df50499c1340fa139cd1c91455e06ca368963a0cf8d232071b3582e8f3f0896e"
    roster_sha = "c2681074a9221b8ff4a7b3d6c4944f45ccf31aafb74d58f1223dbe74fda6e45e"
    if data.hash_file(PREP) != prep_sha or data.hash_file(ROSTER) != roster_sha:
        raise ValueError("Source seals changed")
    prep = json.loads(PREP.read_bytes())
    for v in VIEWS:
        if data.hash_file(data.PRIVATE/(v+".npy")) != prep["physical"][v]:
            raise ValueError("Changed image bank")
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    offsets, labels, visible, entries, counts = training_data(data.roster("fit"))
    n = len(labels)
    X = torch.empty((2,n,64,64), dtype=torch.float32, device="cuda")
    for v, view in enumerate(VIEWS):
        for i in range(0,n,256):
            batch = pixels(data.bank(view)[offsets[i:i+256]], view)
            X[v,i:i+len(batch)] = torch.from_numpy(batch)
    target = torch.as_tensor(labels, device="cuda")
    net = SignNet(len(entries)).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    ledger = []
    torch.cuda.synchronize()
    train_start = time.monotonic()
    for sweep in range(12):
        order = rng.permutation(n)
        views = rng.integers(0,2,size=n)
        views[~visible[:,0]] = 1
        views[~visible[:,1]] = 0
        addresses = np.column_stack((offsets[order],views[order])).astype("<i8")
        checksum = sha256(addresses.tobytes()).hexdigest()
        running = torch.zeros((), device="cuda")
        for i in range(0,n,192):
            subset = order[i:i+192]
            ix = torch.as_tensor(subset, device="cuda")
            vi = torch.as_tensor(views[subset], device="cuda")
            images = jitter(X[vi,ix,None])
            logits = net(images.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits, target[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach() * len(subset)
        mean = running.item()/n
        if not np.isfinite(mean):
            raise ArithmeticError("Nonfinite training loss")
        ledger.append(dict(sweep=sweep+1,presentations=n,updates=(n+191)//192,
                           facsimile=int((views==0).sum()),address_and_view_sha256=checksum,cross_entropy=mean))
        print(json.dumps(ledger[-1]), flush=True)
    train_seconds = time.monotonic() - train_start
    stage = ROOT / "artifacts/oracle_account_fit_release"
    stage.mkdir(exist_ok=False)
    save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()}, str(stage/"signs.safetensors"))
    sparse.save_npz(stage/"transitions.npz", counts)
    (stage/"labels.json.gz").write_bytes(gzip.compress(json.dumps(entries,ensure_ascii=False).encode(),mtime=0))
    paths = [PREP, ROSTER, data.PUBLIC/"fit.jsonl.gz", Path(__file__).resolve(),
             ROOT/"ilm/oracle_account_reader.py", ROOT/"scripts/read_oracle_account.py",
             ROOT/"scripts/etym/oracle_account_data.py", ROOT/"references/oracle_account_reader_protocol.md"]
    receipt = dict(seed=SEED,training_positions=n,updates=sum(x["updates"] for x in ledger),sweeps=ledger,
                   labels=len(entries),bigrams=int(counts.nnz),pairs=int(counts.sum()),
                   parameters=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),
                   train_seconds=train_seconds,elapsed_seconds=time.monotonic()-start,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                   files={p.name:data.hash_file(p) for p in stage.iterdir()},
                   bindings={str(p.relative_to(ROOT)):data.hash_file(p) for p in paths})
    (stage/"fit.json").write_text(json.dumps(receipt,indent=2)+"\n")
    stage.rename(MODEL)
    print(data.hash_file(MODEL/"fit.json"), flush=True)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Physical GPU0 required")
    with (ROOT/"artifacts/ilm_gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = ROOT/"artifacts/e66b_like_text/visual_priority.json"
        with marker.open("x") as claim:
            claim.write(json.dumps(dict(reason="Heji sign sequence fit",pid=os.getpid())))
            claim.flush()
            try:
                run()
            finally:
                if marker.exists() and marker.stat().st_ino == os.fstat(claim.fileno()).st_ino:
                    marker.unlink()
