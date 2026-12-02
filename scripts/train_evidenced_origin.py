"""Fit the four matched combinations of source supervision and request exposure."""

import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from ilm.visual_lm.origin_prose import OriginProseWriter
from scripts.author_evidenced_requests import OUT, MODELS
from scripts.evidenced_origin_data import prepare, questions
from scripts.etym.dictionary_parts import sha
from scripts.prepare_pictured_origin_prose import KEYS
from scripts.train_pictured_origin_prose import reading
from scripts.train_span_choice import gpu_owner
from scripts.train_dictionary_parts import write_json

ARMS = (
    "original_narrow",
    "supported_narrow",
    "original_expanded",
    "supported_expanded",
)


def fit(name, d):
    result = OUT / (name + ".json")
    if result.exists():
        raise FileExistsError(result)
    target_type, bank = name.split("_")
    torch.manual_seed(261211)
    gen = torch.Generator(device="cuda").manual_seed(261211)
    model = OriginProseWriter(d["atlas"], True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    cap = d["cap"]
    prompts = questions(bank == "expanded")
    vectors = [
        torch.from_numpy(np.stack([reading(t) for t in group])).cuda()
        for group in prompts
    ]
    key = torch.from_numpy(np.stack([reading(k) for k in KEYS])).cuda()
    targets = [d["paths"][target_type, mask] for mask in (False, True)]
    width = max(v.shape[1] for v in targets)
    targets = torch.stack(
        [F.pad(v, (0, width - v.shape[1]), value=-100) for v in targets]
    )
    b = 64
    torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()
    losses = []
    for step in range(1, 2401):
        ix = torch.randint(len(d["pages"]), (b,), device="cuda", generator=gen)
        kind = (torch.randint(6, (b,), device="cuda", generator=gen) - 2).clamp_min(0)
        u = torch.rand((b,), device="cuda", generator=gen)
        q = torch.stack([v[(u * len(v)).long()] for v in vectors])[
            kind, torch.arange(b, device="cuda")
        ]
        perm = torch.rand((b, 4), device="cuda", generator=gen).argsort(1)
        hide = torch.rand((b,), device="cuda", generator=gen) < 0.3
        ids = d["pages"][ix].clone()
        ids[hide, 3] = d["empty"]
        available = ids[:, 3] != d["empty"]
        ixval = ids.gather(1, perm)
        target = targets[hide.long(), ix].long()
        single = kind > 0
        target[single] = -100
        # Single requests ask for the term, language or gloss.
        row = torch.tensor([0, 0, 1, 3], device="cuda")[kind]
        target[single, 0] = cap + row[single]
        target[single, 1] = 0
        missing = (kind == 3) & ~available
        target[missing] = -100
        target[missing, : len(d["missing"])] = torch.tensor(d["missing"], device="cuda")
        copied = target >= cap
        rev = perm.argsort(1)
        target = torch.where(
            copied, cap + rev.gather(1, (target - cap).clamp(0, 3)), target
        )
        target = target[:, : (target != -100).sum(1).max()]
        copied = target >= cap
        first = (
            target.gather(1, copied.long().argmax(1)[:, None]).flatten() - cap
        ).clamp(0, 3)
        memory, loc = model.encode(
            q, key[perm], d["features"][ixval], ixval != d["empty"]
        )
        hist = F.pad(target[:, :-1].clamp_min(0), (1, 0), value=model.start)
        logits, _ = model.decode(memory, hist)
        each = F.cross_entropy(logits.transpose(1, 2), target, reduction="none").sum(
            1
        ) / (target != -100).sum(1)
        loc_loss = F.cross_entropy(loc, first, reduction="none")
        has = copied.any(1)
        loss = each.mean() + 0.25 * (loc_loss * has).sum() / has.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        if step % 400 == 0:
            losses.append(float(loss.detach()))
            print(name, step, losses[-1], flush=True)
            if (
                time.monotonic() - clock > 1800
                or torch.cuda.max_memory_allocated() > 12 * 1024**3
            ):
                raise RuntimeError("Registered fit exceeded its resource budget")
    ckpt = MODELS / (name + ".safetensors")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(ckpt),
        metadata={"access": "repeated"},
    )
    write_json(
        result,
        dict(
            weights=sha(ckpt),
            seconds=time.monotonic() - clock,
            peak_bytes=torch.cuda.max_memory_allocated(),
            losses=losses,
            parameters=sum(p.numel() for p in model.parameters()),
            queries=[len(v) for v in vectors],
            steps=2400,
            presentations=153600,
            gpu=torch.cuda.get_device_name(),
            panel=sha(OUT / "panel.json"),
        ),
    )


def main():
    if not (OUT / "panel.json").is_file():
        raise FileNotFoundError(
            "Freeze evaluation wordings and families before fitting"
        )
    if all((OUT / (a + ".json")).exists() for a in ARMS):
        raise FileExistsError("Comparison complete")
    MODELS.mkdir(parents=True, exist_ok=True)
    with gpu_owner():
        d = prepare()
        write_json(
            OUT / "targets.json",
            dict(
                prefix_counts=d["prefixes"],
                variants=d["summary"],
                entries=len(d["pages"]),
            ),
        )
        for arm in ARMS:
            if not (OUT / (arm + ".json")).exists():
                fit(arm, d)


if __name__ == "__main__":
    main()
