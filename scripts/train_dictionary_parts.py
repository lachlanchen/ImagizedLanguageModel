"""Train both registered bilingual print readers on one GPU and store their final states."""

import json
import math
import sqlite3
import time

import cv2
import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm.dictionary_parts import PartField
from scripts.etym.dictionary_parts import (
    DOMAINS,
    FONTS,
    H,
    MODEL,
    RELEASE,
    ROOT,
    W,
    WORK,
    canvas,
    read_json,
    sha,
)
from scripts.etym.prepare_reference_shelf import PRIVATE, PUBLIC
from scripts.train_span_choice import gpu_owner

EVID = ROOT / "references/evidence/dictionary_parts_v1"
SEED = 260202
EPOCHS = 30
BATCH = 256


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def load_rows():
    rows = [
        dict(r, domain=d)
        for d in DOMAINS
        for r in read_json(RELEASE / (d + ".jsonl.gz"))
    ]
    labels = sorted({(r["domain"], r["part"]) for r in rows})
    return rows, labels


def prepare_arrays(rows, labels):
    lookup = {k: i for i, k in enumerate(labels)}
    train = [r for r in rows if r["split"] == "train"]
    x = np.stack([canvas(r["word"]) for r in train])
    y = np.array([lookup[r["domain"], r["part"]] for r in train])
    return (
        torch.from_numpy(x).cuda(),
        torch.from_numpy(y).cuda(),
        np.array([r["domain"] == "zh" for r in train]),
    )


def build_patches():
    audit = json.loads(PUBLIC.read_text())
    banks = []
    counts = {}
    gen = np.random.default_rng(SEED)
    for key, r in audit.items():
        if not r.get("ink_regions"):
            continue
        with sqlite3.connect(
            f'file:{PRIVATE/(key+".sqlite3")}?mode=ro', uri=True
        ) as conn:
            eligible = np.fromiter(
                (
                    row[0]
                    for row in conn.execute("SELECT id FROM clean_ink ORDER BY id")
                ),
                dtype=np.int64,
            )
            ids = np.sort(gen.choice(eligible, min(len(eligible), 9000), replace=False))
            blocks = []
            seen = set()
            for j in ids:
                blob, h = conn.execute(
                    "SELECT png,sha256 FROM ink WHERE id=?", (int(j),)
                ).fetchone()
                if h in seen:
                    continue
                seen.add(h)
                im = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
                ih, iw = im.shape
                if iw > ih * 5:
                    off = int(gen.integers(iw - ih * 5 + 1))
                    im = im[:, off : off + ih * 5]
                ratio = min((W - 2) / im.shape[1], (H - 2) / im.shape[0])
                small = cv2.resize(
                    im,
                    (
                        max(1, round(im.shape[1] * ratio)),
                        max(1, round(im.shape[0] * ratio)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
                ink = np.maximum(float(np.percentile(small, 95)) - small, 0)
                if ink.max() < 24:
                    continue
                item = np.zeros((H, W), np.uint8)
                left = int(gen.integers(W - small.shape[1] + 1))
                top = (H - small.shape[0]) // 2
                item[top : top + small.shape[0], left : left + small.shape[1]] = (
                    np.uint8(ink * 255 / ink.max())
                )
                blocks.append(item)
                if len(blocks) == 8192:
                    break
            if not blocks:
                continue
            counts[key] = len(blocks)
            banks.append(torch.from_numpy(np.stack(blocks)).cuda())
    if "oracle-epub" not in counts or len(banks) < 8:
        raise RuntimeError("Incomplete reference shelf")
    return banks, counts


def warmup(net, banks):
    decoder = nn.Sequential(
        nn.Conv2d(64, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 16, 1), nn.PixelShuffle(4)
    ).cuda()
    opt = torch.optim.AdamW([*net.stem.parameters(), *decoder.parameters()], lr=0.0008)
    first = last = None
    for step in range(2000):
        # Each source gets one full minibatch per cycle, irrespective of its size.
        source = banks[step % len(banks)]
        im = (
            source[torch.randint(len(source), (128,), device="cuda")][:, None].float()
            / 255
        )
        mask = (
            (torch.rand((len(im), 1, H // 4, W // 4), device="cuda") < 0.40)
            .repeat_interleave(4, 2)
            .repeat_interleave(4, 3)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = decoder(net.stem(im.masked_fill(mask, 0)))
            per = F.binary_cross_entropy_with_logits(
                logits.float(), im, reduction="none"
            ) * (1 + 3 * im)
            loss = (per * mask).sum() / mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0:
            first = loss.item()
        if step == 1999:
            last = loss.item()
    return {
        "updates": 2000,
        "batch_size": 128,
        "first_batch_loss": first,
        "last_batch_loss": last,
    }


def supervise(net, x, y, is_zh):
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.002)
    en, zh = np.flatnonzero(~is_zh), np.flatnonzero(is_zh)
    rng = np.random.default_rng(SEED)
    log = []
    for epoch in range(EPOCHS):
        # Six repeats give rare Chinese classes sufficient exposure on the shared pass.
        order = np.concatenate([en, np.tile(zh, 6)])
        rng.shuffle(order)
        groups = torch.from_numpy(order).cuda().split(BATCH)
        opt.param_groups[0]["lr"] = (
            0.00008 + 0.00092 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        )
        total = torch.zeros((), device="cuda")
        for ix in groups:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x[ix, None].float() / 255)
                loss = F.cross_entropy(logits, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        log.append(float(total) / len(order))
        if epoch % 5 == 0:
            print("epoch", epoch + 1, "loss", log[-1], flush=True)
    return log


def main():
    if (EVID / "fit.json").exists():
        raise FileExistsError("Completed fit exists")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    rows, labels = load_rows()
    MODEL.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    write_json(MODEL / "labels.json", labels)
    info = {
        "gpu": torch.cuda.get_device_name(0),
        "seed": SEED,
        "font_hashes": [sha(p) for p in FONTS],
        "arms": {},
    }
    with gpu_owner():
        x, y, z = prepare_arrays(rows, labels)
        for arm in ["supervised", "book_warm"]:
            torch.manual_seed(SEED)
            net = PartField(len(labels)).cuda()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            result = {}
            if arm == "book_warm":
                banks, counts = build_patches()
                result.update(source_patches=counts, reconstruction=warmup(net, banks))
                del banks
            result["loss"] = supervise(net, x, y, z)
            torch.cuda.synchronize()
            result.update(
                seconds=time.monotonic() - start,
                peak_allocated=torch.cuda.max_memory_allocated(),
                parameters=sum(p.numel() for p in net.parameters()),
            )
            if result["seconds"] > 45 * 60 or result["peak_allocated"] > 16 * 2**30:
                raise RuntimeError("Resource ceiling exceeded")
            path = MODEL / (arm + ".safetensors")
            tmp = path.with_suffix(".tmp")
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                str(tmp),
            )
            tmp.replace(path)
            result["sha256"] = sha(path)
            info["arms"][arm] = result
            write_json(WORK / "training_progress.json", info)
            print("completed", arm, result["seconds"], flush=True)
            del net
    write_json(EVID / "fit.json", info)


if __name__ == "__main__":
    main()
