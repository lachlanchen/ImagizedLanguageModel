"""Fit the paired optical encoder, then construct the two reference galleries."""
import argparse
from collections import Counter, defaultdict
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from ilm.seal_gloss import atlas_image, canonical, optical, short_gloss
from ilm.seal_gloss_reader import SealEncoder, SealReader, digest
from scripts.etym import shuowen_codh_source as data


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/seal_gloss_reader"
ATLAS = ROOT / "datasets/ilm_etym/glyphs/evobc_seal.parquet"
SEED = 20261204


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def mask_hash(mask):
    return hashlib.sha256(mask.tobytes()).hexdigest()


def distorted(batch):
    n = batch.size(0)
    parameters = torch.rand(n, 6, device=batch.device) * 2 - 1
    angle = parameters[:, 0] * 0.11
    sx = 1 + parameters[:, 1] * 0.14
    sy = 1 + parameters[:, 2] * 0.14
    transform = torch.stack([sx * angle.cos(), -angle.sin() + parameters[:, 3] * 0.08,
                             parameters[:, 4] * 0.08, angle.sin(), sy * angle.cos(),
                             parameters[:, 5] * 0.08], dim=1).reshape(n, 2, 3)
    grid = F.affine_grid(transform, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False)


def datasets(roster, excluded_hashes):
    by_head = defaultdict(list)
    for record in data.xu_entries():
        by_head[record["char"]].append(record)
    entries = {}
    for head, records in by_head.items():
        if len(records) == 1 and (gloss := short_gloss(records[0]["text"])):
            entries[head] = dict(id=records[0]["id"], gloss=gloss, text=records[0]["text"])
    glyphs = []
    fit_heads = set()
    with data.crop_archive() as load:
        for row in roster:
            head = row["head"]
            if head in fit_heads or entries[head]["gloss"] != row["gloss"]:
                raise ValueError("Invalid training headword")
            fit_heads.add(head)
            mask = canonical(load(row["id"]))
            signature = mask_hash(mask)
            if signature in excluded_hashes or row["canonical_sha256"] != signature:
                raise ValueError("Training and held crop tables disagree")
            glyphs.append((row["id"], head, mask, True))
    for batch in pq.ParquetFile(ATLAS).iter_batches(columns=["char", "glyph_id", "bits"]):
        for row in batch.to_pylist():
            if row["char"] in entries:
                glyphs.append((row["glyph_id"], row["char"], canonical(atlas_image(row["bits"])), False))
    glyphs.sort(key=lambda item: item[0])
    rows, images = [], []
    book, atlas = defaultdict(list), defaultdict(list)
    exclusions = []
    for ref, head, mask, codh in glyphs:
        if not mask.any():
            continue
        signature = mask_hash(mask)
        i = len(rows)
        is_fit = head in fit_heads
        rows.append(dict(ref=ref, head=head, closed=is_fit, canonical_sha256=signature))
        images.append(mask)
        if is_fit and signature not in excluded_hashes:
            (book if codh else atlas)[head].append(i)
        elif is_fit:
            exclusions.append(ref)
    if len({r["ref"] for r in rows}) != len(rows):
        raise ValueError("Duplicate gallery address")
    counts = Counter(entries[h]["gloss"] for h in fit_heads)
    most = min(counts, key=lambda g: (-counts[g], g))
    frequency = min(h for h in fit_heads if entries[h]["gloss"] == most)
    return np.stack(images), rows, entries, frequency, book, atlas, exclusions


def fit(model, masks, book, atlas):
    # Allocate on the accelerator only images that are admitted for optimization.
    indices = sorted({i for bank in (book, atlas) for v in bank.values() for i in v})
    local = {idx: i for i, idx in enumerate(indices)}
    store = torch.from_numpy(masks[indices]).to("cuda")[:, None]
    rng = np.random.default_rng(SEED)
    heads = sorted(book)
    batch_size = min(96, len(heads))
    if batch_size < 2:
        raise ValueError("Insufficient distinct training heads")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    targets = torch.arange(batch_size, device="cuda")
    ledger = []
    model.train()
    for step in range(1200):
        first, second = [], []
        for k in rng.choice(len(heads), size=batch_size, replace=False):
            head = heads[k]
            first.append(book[head][0])
            options = atlas.get(head) or book[head]
            second.append(options[rng.integers(len(options))])
        selected = torch.tensor([local[i] for i in first + second], device="cuda")
        z1, z2 = model(distorted(store[selected].float())).chunk(2)
        logits = z1 @ z2.T / 0.10
        loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ledger.append(dict(step=step + 1, indices_sha256=hashlib.sha256(
            np.asarray(first + second, dtype="<i4").tobytes()).hexdigest(), loss=float(loss.detach())))
    return ledger


def run(args):
    if MODEL.exists():
        raise FileExistsError(MODEL)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if digest(data.RECEIPT) != args.data_sha or digest(args.reservation) != args.reservation_sha:
        raise ValueError("Source or evaluation reservation hash mismatch")
    supplement = ROOT / "references/evidence/seal_gloss_qwen/reservation.json"
    if digest(supplement) != args.supplement_sha:
        raise ValueError("Supplementary source panel mismatch")
    admission = json.loads(args.reservation.read_text())
    paths = [args.training, *args.held]
    if any(admission["files"].get(p.name) != digest(p) for p in paths):
        raise ValueError("Rosters outside the signed reservation")
    held = [row for p in args.held for row in read_rows(p)]
    held_hashes = {row["canonical_sha256"] for row in held}
    roster = read_rows(args.training)
    start = time.perf_counter()
    masks, rows, entries, frequency, book, atlas, exclusions = datasets(roster, held_hashes)
    preparation_seconds = time.perf_counter() - start
    model = SealEncoder().cuda()
    fit_start = time.perf_counter()
    ledger = fit(model, masks, book, atlas)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - fit_start
    peak = torch.cuda.max_memory_allocated()
    model.cpu().eval()
    private = ROOT / "artifacts/seal_gloss_fit"
    private.mkdir(exist_ok=True)
    (private / "steps.jsonl.gz").write_bytes(gzip.compress(
        b"".join(json_bytes(r) + b"\n" for r in ledger), mtime=0))
    build_start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as staging:
        stage = Path(staging)
        with torch.inference_mode():
            embeddings = np.concatenate([model(torch.from_numpy(masks[k:k+128, None]).float()).numpy()
                                         for k in range(0, len(rows), 128)])
        fixed = np.stack([optical(mask) for mask in masks])
        bits = np.packbits(masks.reshape(len(rows), -1), axis=1)
        np.savez_compressed(stage / "gallery.npz", bits=bits, optical=fixed, learned=embeddings)
        payload = dict(rows=rows, entries=entries, frequency=frequency)
        (stage / "dictionary.json.gz").write_bytes(gzip.compress(json_bytes(payload), mtime=0))
        save_file(model.state_dict(), stage / "encoder.safetensors")
        pins = [data.RECEIPT, data.XU, ATLAS, args.reservation, supplement, data.PUBLIC/"page_audit.json", *paths, ROOT / "references/seal_gloss_reader_protocol.md",
                ROOT / "ilm/seal_gloss.py", ROOT / "ilm/seal_gloss_reader.py", Path(__file__).resolve(),
                ROOT / "scripts/read_seal_gloss.py", Path(data.__file__).resolve()]
        release = dict(seed=SEED, updates=len(ledger), train_heads=len(book),
                       paired_atlas_heads=sum(bool(atlas.get(h)) for h in book),
                       train_examples_per_update=min(96, len(book)), gallery_images=len(rows),
                       gallery_heads=len({r["head"] for r in rows}), excluded_training_atlas=exclusions,
                       rows_sha256=digest(private / "steps.jsonl.gz"),
                       bindings={str(p.resolve().relative_to(ROOT)):digest(p) for p in pins},
                       files={p.name:digest(p) for p in stage.iterdir()}, trainable=sum(p.numel() for p in model.parameters()),
                       times_seconds=dict(preparation=preparation_seconds, optimization=fit_seconds,
                                          index=time.perf_counter()-build_start),
                       peak_cuda_allocated=peak, device=torch.cuda.get_device_name(0),
                       process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads())
        (stage / "fit.json").write_text(json.dumps(release, indent=2) + "\n")
        with data.crop_archive() as load:
            img = load(roster[0]["id"])
        expected = SealReader(model, payload, bits, fixed, embeddings).read(img)
        if SealReader.load(stage).read(img) != expected:
            raise ValueError("Terminal CPU restore did not reproduce the first complete training record")
        os.rename(stage, MODEL)
    print(json.dumps({"fit": digest(MODEL/"fit.json"), "train_heads":len(book), "updates":len(ledger),
                      "gallery":len(rows), "seconds":fit_seconds}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-sha", required=True)
    parser.add_argument("--reservation", type=Path, required=True)
    parser.add_argument("--reservation-sha", required=True)
    parser.add_argument("--supplement-sha", required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--held", type=Path, required=True, nargs=2)
    args = parser.parse_args()
    with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise RuntimeError("Select the registered physical GPU 0")
        marker = ROOT / "artifacts/e66b_like_text/visual_priority.json"
        marker.parent.mkdir(exist_ok=True)
        with marker.open("x") as claim:
            claim.write(json.dumps({"pid":os.getpid(), "reason":"Shuowen seal gloss reader"}))
            claim.flush()
            try:
                run(args)
            finally:
                if marker.exists() and marker.stat().st_ino == os.fstat(claim.fileno()).st_ino:
                    marker.unlink()


if __name__ == "__main__":
    main()
