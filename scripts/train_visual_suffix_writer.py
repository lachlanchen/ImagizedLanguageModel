"""Compare free writing with and without one learned crop of a copied run."""

from hashlib import sha256
import json
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from ilm.visual_lm.natural_reason import (
    VisualAnswerer,
    CroppingWriter,
    crop_word,
    last_ink,
    shape,
)
from scripts.natural_reason_data import MODELS as BASE, ROOT, SEED, digest
from scripts.train_natural_reason_writer import matrix, training_corpus
from scripts.test_natural_reason_writer import store

MODELS = ROOT / "models/visual_suffix_writer"
RESULT = ROOT / "references/evidence/visual_suffix_writer_v1"
WORK = ROOT / "artifacts/visual_suffix_writer_v1"


def matched():
    if (RESULT / "fit.json").exists() or list(MODELS.glob("*.safetensors")):
        raise FileExistsError(MODELS)
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED + 1)
    corpus = training_corpus()
    prior = VisualAnswerer.load(BASE, "common")
    known = list(prior.atlas)
    source_words = {w for src, _, _, _ in corpus for w in src}
    unseen = sorted(
        (source_words | {crop_word(w) for w in source_words}) - set(known),
        key=lambda w: sha256(w).digest(),
    )
    words = known + unseen
    ids = {w: i for i, w in enumerate(words)}
    feat = torch.from_numpy(np.stack([shape(w) for w in words]))
    last = torch.from_numpy(np.stack([last_ink(w) for w in words]))
    cut = torch.tensor([ids.get(crop_word(w), 0) for w in words])
    src = matrix([[ids[w] for w in s] for s, _, _, _ in corpus], -2)
    region = matrix([r[1] for r in corpus], 0)
    review = torch.tensor([i for i, r in enumerate(corpus) if r[3]])
    target = matrix(
        [[ids[w] for w in r[k]] + [0] for k in (2, 3) for r in corpus], -100
    )
    stats = {}
    for arm in ["whole", "crop"]:
        base = VisualAnswerer.load(BASE, "common").net
        model = base
        if arm == "crop":
            model = CroppingWriter(len(known))
            load = model.load_state_dict(base.state_dict(), strict=False)
            assert (
                load.missing_keys == ["trim.weight", "trim.bias"]
                and not load.unexpected_keys
            )
        model.train()
        rng = torch.Generator().manual_seed(SEED + 1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        samples = sha256()
        start = time.monotonic()
        losses = []
        for step in range(300):
            picks = torch.randint(len(corpus), (9,), generator=rng)
            checked = review[torch.randint(len(review), (3,), generator=rng)]
            ix = torch.cat([picks, checked])
            samples.update(ix.numpy().tobytes())
            y = target[torch.cat([picks, checked + len(corpus)])]
            y = y[:, : int(y.ne(-100).sum(1).max())]
            s = src[ix]
            s = s[:, : int(s.ne(-2).sum(1).max())]
            safe = s.clamp_min(0)
            history = F.pad(y[:, :-1], (1, 0), value=-1)
            enc = model.encode(feat[safe], region[ix, : s.shape[1]])
            vocab, ptr, _ = model.scores(enc, feat[history.clamp_min(0)], history, s)
            score = vocab.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)

            def add_routes(current, positions, prob):
                match = positions[:, None].eq(y.unsqueeze(-1)) & y.gt(0).unsqueeze(-1)
                return torch.logaddexp(
                    current, prob.masked_fill(~match, -1e9).logsumexp(-1)
                )

            if arm == "crop":
                dest = cut[safe]
                ptr, trim = model.split_copy(ptr, last[safe], dest.ne(0) & s.ge(0))
                score = add_routes(score, dest, trim)
            score = add_routes(score, s, ptr)
            loss = -score[y.ne(-100)].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            if step % 50 == 0 or step == 299:
                losses.append([step + 1, float(loss.detach())])
                print(arm, losses[-1], flush=True)
        model_file = MODELS / (arm + ".safetensors")
        save_file(model.state_dict(), str(model_file))
        stats[arm] = dict(
            weights=digest(model_file),
            draws=samples.hexdigest(),
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in model.parameters()),
            losses=losses,
        )
    assert stats["crop"]["draws"] == stats["whole"]["draws"]
    store(
        RESULT / "fit.json",
        dict(
            arms=stats,
            parent=digest(BASE / "common.safetensors"),
            atlas=digest(BASE / "atlas.zip"),
            seed=SEED + 1,
            updates=300,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    matched()
