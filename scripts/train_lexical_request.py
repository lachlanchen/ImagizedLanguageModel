"""Train matched pictured-request readers against relations attested together in the graph."""

import time
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from ilm.visual_lm.lexical_request import OpticalRequestEncoder
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.etym.word_graph import PROMPTS
from scripts.lexical_request_data import (
    NAMES,
    PRIVATE,
    RESULT,
    SEED,
    WEIGHTS,
    card_rows,
    sample_records,
)
from scripts.train_dictionary_parts import write_json
from scripts.train_span_choice import gpu_owner
from scripts.write_word_graph import GraphWriter


class ImageStrings:
    """Cache optical measurements of actual raster cells; indices address the cache only."""

    def __init__(self, texts, device):
        texts = sorted(set(texts))
        self.index = {t: i for i, t in enumerate(texts)}
        chars = sorted(set("".join(texts)))
        index = {c: i for i, c in enumerate(chars, 1)}
        pixels = np.stack([np.zeros((32, 32), np.uint8)] + [tile(c) for c in chars])
        eye = GraphWriter().language.to(device)
        with torch.no_grad():
            self.features = torch.cat(
                [eye.optical(b.to(device)) for b in torch.from_numpy(pixels).split(256)]
            )
        self.length = torch.tensor([len(s) for s in texts], device=device)
        cells = np.zeros((len(texts), int(self.length.max())), np.int32)
        for i, s in enumerate(texts):
            cells[i, : len(s)] = [index[c] for c in s]
        self.grid = torch.tensor(cells, device=device)

    def encode(self, net, ids):
        lens = self.length[ids]
        return net(self.features[self.grid[ids, : int(lens.max())].long()], lens)


def fit(arm, data, images):
    dest = RESULT / (arm + ".json")
    if dest.exists():
        raise FileExistsError(arm + " already fitted")
    torch.manual_seed(SEED)
    device = "cuda"
    net = OpticalRequestEncoder().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.01)
    labels = torch.tensor([NAMES.index(r["target"]) for r in data], device=device)
    offered = torch.tensor(
        [[k in r["keys"] for k in NAMES] for r in data], device=device
    )
    prompts = torch.tensor([images.index[r[arm]] for r in data], device=device)
    key = torch.tensor([images.index[PROMPTS[k][0]] for k in NAMES], device=device)
    losses = []
    acc = 0.0
    start = time.monotonic()
    g = torch.Generator(device=device).manual_seed(SEED)
    for step in range(1, 1201):
        # Keep both requests about a page together, including the reciprocal contrast.
        ix = torch.randint(len(data) // 2, (48,), device=device, generator=g) * 2
        ix = torch.stack((ix, ix + 1), dim=1).flatten()
        q = images.encode(net, prompts[ix])
        k = images.encode(net, key)
        logits = 16 * q @ k.T
        visible = logits.masked_fill(~offered[ix], -torch.inf)
        loss = 0.5 * (
            F.cross_entropy(visible, labels[ix]) + F.cross_entropy(logits, labels[ix])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        acc += float(loss.detach())
        if step % 100 == 0:
            losses.append(acc / 100)
            acc = 0.0
            print(arm, step, round(losses[-1], 4), flush=True)
            if (
                time.monotonic() - start > 1800
                or torch.cuda.max_memory_allocated() > 12 * 1024**3
            ):
                raise RuntimeError("Registered fit exceeded resource ceiling")
    ckpt = WEIGHTS / (arm + ".safetensors")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        str(ckpt),
    )
    write_json(
        dest,
        dict(
            steps=1200,
            queries=115200,
            losses=losses,
            weights=sha(ckpt),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            gpu=torch.cuda.get_device_name(),
            parameters=sum(p.numel() for p in net.parameters()),
        ),
    )


def main():
    if (RESULT / "paired.json").exists():
        raise FileExistsError("Comparison already fitted")
    RESULT.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    data = sample_records(card_rows("train"))
    write_json(PRIVATE / "training.json", data)
    keys = [PROMPTS[k][0] for k in NAMES]
    with gpu_owner():
        images = ImageStrings(
            keys + [r[arm] for r in data for arm in ("direct", "paired")], "cuda"
        )
        for arm in ("direct", "paired"):
            if not (RESULT / (arm + ".json")).exists():
                fit(arm, data, images)
    from collections import Counter

    write_json(
        RESULT / "training.json",
        dict(
            sources=Counter(r["source"] for r in data),
            heads=len({(r["source"], r["head"]) for r in data}),
            distinct={k: len({r[k] for r in data}) for k in ("direct", "paired")},
            material=sha(PRIVATE / "training.json"),
        ),
    )


if __name__ == "__main__":
    main()
