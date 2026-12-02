"""Run the matched localized and unaided visual clause fits on the project GPU."""

from collections import Counter
import time
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from ilm.visual_lm.lexical_clause import LexicalClauseWriter
from scripts.etym.dictionary_parts import sha
from scripts.etym.word_graph import PROMPTS
from scripts.lexical_clause_data import EVIDENCE, MODELS, SEED, supervision, training
from scripts.lexical_request_data import NAMES, WEIGHTS
from scripts.train_dictionary_parts import write_json
from scripts.train_lexical_request import ImageStrings
from scripts.train_span_choice import gpu_owner
from scripts.write_word_graph import GraphWriter


def fit(arm, rows, images, keys):
    receipt = EVIDENCE / (arm + ".json")
    if receipt.exists():
        raise FileExistsError(receipt)
    torch.manual_seed(SEED)
    atlas, paths = supervision()
    net = LexicalClauseWriter(torch.from_numpy(atlas)).cuda()
    net.eye.load_state_dict(GraphWriter().language.eye.state_dict())
    net.reader.load_state_dict(load_file(str(WEIGHTS / "paired.safetensors")))
    optimizer = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=0.0006
    )
    target = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(paths[k]) for k in NAMES], batch_first=True, padding_value=-100
    ).cuda()
    history = F.pad(target[:, :-1].clamp_min(0), (1, 0), value=net.start)
    ids = torch.tensor([images.index[r[0]] for r in rows], device="cuda")
    labels = torch.tensor([NAMES.index(r[1]) for r in rows], device="cuda")
    offered = torch.tensor([[k in r[2] for k in NAMES] for r in rows], device="cuda")
    bounds = torch.tensor([r[3] for r in rows], device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()
    losses = []
    for step in range(1, 1201):
        ix = torch.randint(len(rows), (96,), device="cuda", generator=gen)
        lens = images.length[ids[ix]]
        width = int(lens.max())
        features = images.features[images.grid[ids[ix], :width].long()]
        q, logw = net.score_question(features, lens)
        k = images.encode(net.reader, keys)
        y = labels[ix]
        logits = 16 * q @ k.T
        relation = (
            F.cross_entropy(logits, y)
            + F.cross_entropy(logits.masked_fill(~offered[ix], -1e4), y)
        ) / 2
        # Compute once for each distinct physical key in this batch, then weight by its incidence.
        predictions, _ = net.decode(k, history)
        action = F.cross_entropy(predictions[y].transpose(1, 2), target[y])
        p = torch.arange(width, device="cuda")[None]
        valid = (p >= bounds[ix, :1]) & (p < bounds[ix, 1:])
        span = (-(logw * valid).sum(1) / valid.sum(1).clamp_min(1)).sum() / valid.any(
            1
        ).sum().clamp_min(1)
        loss = relation + action + (0.5 * span if arm == "localized" else 0.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            losses.append(
                [round(float(a.detach()), 5) for a in (relation, action, span)]
            )
            print(arm, step, losses[-1], flush=True)
            if (
                time.monotonic() - clock > 1800
                or torch.cuda.max_memory_allocated() > 12 * 1024**3
            ):
                raise RuntimeError("Resource limit exceeded")
    ckpt = MODELS / (arm + ".safetensors")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        str(ckpt),
    )
    write_json(
        receipt,
        dict(
            weights=sha(ckpt),
            seconds=time.monotonic() - clock,
            peak_bytes=torch.cuda.max_memory_allocated(),
            gpu=torch.cuda.get_device_name(),
            steps=1200,
            presentations=115200,
            records=len(rows),
            annotated=sum(r[3][0] >= 0 for r in rows),
            training_sources=Counter(r[4] for r in rows),
            unique_real_entries=len({(r[4], r[5]) for r in rows if r[5]}),
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            atlas=len(atlas),
            last_batch_losses=losses,
        ),
    )


def main():
    MODELS.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    if (EVIDENCE / "localized.json").exists():
        raise FileExistsError("Both registered fits already exist")
    with gpu_owner():
        rows = training()
        names = [PROMPTS[k][0] for k in NAMES]
        images = ImageStrings(names + [r[0] for r in rows], "cuda")
        keys = torch.tensor([images.index[k] for k in names], device="cuda")
        for arm in ("unaided", "localized"):
            if not (EVIDENCE / (arm + ".json")).exists():
                fit(arm, rows, images, keys)


if __name__ == "__main__":
    main()
