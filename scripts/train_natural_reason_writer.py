"""Train one optical copy/generate model and two matched adaptations on CPU."""

import copy
import json
import resource
import time
import zipfile
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from ilm.visual_lm.natural_reason import ReasonWriter, shape
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    MODELS,
    QUESTION,
    RESULT,
    SEED,
    digest,
    records,
    runs,
    silver,
)


def training_corpus():
    labels = {r["source_sha"]: r for r in records(LABELS)}
    source_rows = [
        r
        for r in records(DATA)
        if r["split"] == "train"
        and labels.get(r["source_sha"], {}).get("status") != "quarantine"
    ]
    q = runs(QUESTION)
    corpus = []
    for r in source_rows:
        head, body = runs(r["head"]), runs(r["source"])
        annotated = labels.get(r["source_sha"], {}).get("answer")
        corpus.append(
            (
                head + body + q,
                [1] * len(head) + [2] * len(body) + [3] * len(q),
                runs(silver(r)),
                runs(annotated) if annotated else [],
            )
        )
    if len(source_rows) != 662 or sum(bool(r[3]) for r in corpus) != 31:
        raise ValueError("Training panel changed")
    return corpus


def matrix(rows, pad):
    data = torch.full((len(rows), max(map(len, rows))), pad, dtype=torch.long)
    for i, r in enumerate(rows):
        data[i, : len(r)] = torch.tensor(r)
    return data


def fit():
    if (RESULT / "fit.json").exists() or list(MODELS.glob("*.safetensors")):
        raise FileExistsError("Preserve completed weights")
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    corpus = training_corpus()
    sort_key = lambda w: sha256(w).digest()
    atlas = [b""] + sorted({w for _, _, s, a in corpus for w in s + a}, key=sort_key)
    ids = {w: i for i, w in enumerate(atlas)}
    others = sorted(
        {w for s, _, _, _ in corpus for w in s if w not in ids}, key=sort_key
    )
    ids.update({w: i for i, w in enumerate(others, len(atlas))})
    with zipfile.ZipFile(MODELS / "atlas.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i, w in enumerate(atlas[1:], 1):
            z.writestr(f"{i:06d}.ink", w)
    feats = torch.from_numpy(np.stack([shape(w) for w in atlas + others]))

    src = matrix([[ids[w] for w in s] for s, _, _, _ in corpus], -2)
    regions = matrix([types for _, types, _, _ in corpus], 0)
    target = [
        matrix([[ids[w] for w in r[k]] + [0] for r in corpus], -100) for k in (2, 3)
    ]
    reviewed = torch.tensor([i for i, r in enumerate(corpus) if r[3]])
    net = ReasonWriter(len(atlas))
    stats = {}

    def train(arm, model, pages, answers, steps, lr):
        started = time.monotonic()
        rng = torch.Generator().manual_seed(SEED if arm == "common" else SEED + 1)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        losses, samples = [], sha256()
        for step in range(steps):
            ix = pages[torch.randint(len(pages), (12,), generator=rng)]
            samples.update(ix.numpy().tobytes())
            s = src[ix]
            s = s[:, : int((s != -2).sum(1).max())]
            region = regions[ix, : s.shape[1]]
            y = answers[ix]
            y = y[:, : int(y.ne(-100).sum(1).max())]
            history = F.pad(y[:, :-1], (1, 0), value=-1)
            enc = model.encode(feats[s.clamp_min(0)], region)
            vocab, ptr, _ = model.scores(enc, feats[history.clamp_min(0)], history, s)
            routes = s[:, None].eq(y.unsqueeze(-1)) & y.gt(0).unsqueeze(-1)
            copied = ptr.masked_fill(~routes, -1e9).logsumexp(-1)
            emitted = vocab.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            loss = -torch.logaddexp(emitted, copied)[y.ne(-100)].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} step {step}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            if step % 50 == 0 or step + 1 == steps:
                losses.append([step + 1, float(loss.detach())])
                print(arm, losses[-1], flush=True)
        save_file(model.state_dict(), str(MODELS / (arm + ".safetensors")))
        stats[arm] = dict(
            updates=steps,
            seconds=time.monotonic() - started,
            loss_observations=losses,
            sample_order=samples.hexdigest(),
            weights=digest(MODELS / (arm + ".safetensors")),
        )

    train("common", net, torch.arange(len(corpus)), target[0], 500, 0.002)
    train("source", copy.deepcopy(net), reviewed, target[0], 150, 0.0006)
    train("editorial", copy.deepcopy(net), reviewed, target[1], 150, 0.0006)
    assert stats["source"]["sample_order"] == stats["editorial"]["sample_order"]
    receipt = dict(
        arms=stats,
        source_sha=digest(DATA),
        labels_sha=digest(LABELS),
        train_entries=len(corpus),
        reviewed_entries=len(reviewed),
        atlas=digest(MODELS / "atlas.zip"),
        atlas_entries=len(atlas) - 1,
        trainables=sum(p.numel() for p in net.parameters()),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (RESULT / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    fit()
