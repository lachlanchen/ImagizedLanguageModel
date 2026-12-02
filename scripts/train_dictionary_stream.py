"""Train and measure the optical dictionary language and question model on one GPU."""

from collections import Counter
import json
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.dictionary_stream import DictionaryStream
from scripts.etym.dictionary_parts import MODEL, sha
from scripts.etym.dictionary_stream import QUESTIONS, RESULTS, SEED, WEIGHTS, WORK, tile
from scripts.train_dictionary_parts import write_json
from scripts.train_span_choice import gpu_owner

BATCH = 128


class Frames:
    def __init__(self, dataset, model):
        qa = dataset["qa"]
        train, test = dataset["lm"]
        counts = Counter("".join(w for s, w in train))
        self.classes = sorted(counts, key=lambda c: (-counts[c], c))[:512]
        questions = [
            q for types in QUESTIONS.values() for group in types for q in group
        ]
        strings = [r["page"] for r in qa] + questions + [w for _, w in train + test]
        chars = sorted(set("".join(strings)))
        self.keys = {c: i + 1 for i, c in enumerate(chars)}
        self.ink = np.stack([np.zeros((32, 32), np.uint8)] + [tile(c) for c in chars])
        device = next(model.parameters()).device
        self.features = torch.cat(
            [
                model.optical(torch.from_numpy(arr).to(device))
                for arr in np.array_split(self.ink, (len(chars) // 256) + 1)
            ]
        )
        self.class_ids = torch.tensor(
            [self.keys[c] for c in self.classes], device=device
        )
        self.targets = torch.full((len(chars) + 1,), -100, device=device)
        self.targets[self.class_ids] = torch.arange(len(self.classes), device=device)
        self.counts = torch.tensor([counts[c] for c in self.classes], device=device)
        self.device = device

    def encode(self, strings, width=None):
        width = width or max(map(len, strings))
        array = np.zeros((len(strings), width), dtype=np.int32)
        for i, s in enumerate(strings):
            array[i, : len(s)] = [self.keys[c] for c in s]
        return torch.from_numpy(array).to(self.device).long()


def quantities(net, f, seq, groups):
    nums = {}
    net.eval()
    unigram = -(f.counts / f.counts.sum()).log2()
    with torch.inference_mode():
        for i in range(0, len(seq), BATCH):
            b = seq[i : i + BATCH]
            target = f.targets[b[:, 1:]]
            pred = net.language(f.features[b[:, :-1]])[0]
            nll = F.cross_entropy(
                pred.transpose(1, 2), target, reduction="none"
            ) / np.log(2)
            eligible = target != -100
            sums = (
                torch.stack(
                    (
                        eligible.sum(1),
                        (b[:, 1:] != 0).sum(1),
                        nll.sum(1),
                        (unigram[target.clamp(min=0)] * eligible).sum(1),
                        ((pred.argmax(-1) == target) & eligible).sum(1),
                    ),
                    1,
                )
                .cpu()
                .numpy()
            )
            for g, v in zip(groups[i : i + BATCH], sums):
                for group in (g, "total"):
                    if group not in nums:
                        nums[group] = np.zeros(5)
                    nums[group] += v
    return {
        k: dict(
            scored=int(v[0]),
            all_positions=int(v[1]),
            bits=v[2] / v[0],
            unigram_bits=v[3] / v[0],
            top1=int(v[4]),
        )
        for k, v in nums.items()
    }


def checkpoint(net, path):
    tmp = path.with_suffix(".tmp")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        str(tmp),
    )
    tmp.replace(path)


def train():
    if (RESULTS / "fit.json").exists():
        raise FileExistsError("The fit is complete")
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = json.loads((WORK / "corpus.json").read_text())
    torch.manual_seed(SEED)
    net = DictionaryStream(512).cuda()
    parent = MODEL / "two_faces.safetensors"
    net.eye.load_state_dict(
        {k[5:]: v for k, v in load_file(str(parent)).items() if k.startswith("stem.")}
    )
    f = Frames(data, net)
    np.save(
        WEIGHTS / "alphabet.npy", f.ink[f.class_ids.cpu().numpy()], allow_pickle=False
    )
    segments = [f.encode([w for _, w in rows], 65) for rows in data["lm"]]
    src_test = [s for s, _ in data["lm"][1]]
    info = dict(
        corpus=sha(WORK / "corpus.json"),
        eye=sha(parent),
        gpu=torch.cuda.get_device_name(),
        seed=SEED,
        lm_sources=[dict(Counter(s for s, _ in rows)) for rows in data["lm"]],
        qa_sources=dict(
            Counter(
                r["lang"] + ("-test" if r["held"] else "-train") for r in data["qa"]
            )
        ),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    # Epoch-boundary state allows interrupted work to continue with exactly the next permutation.
    resume = WORK / "training.pt"
    state = torch.load(resume, weights_only=False) if resume.exists() else {}
    if state and state["corpus"] != info["corpus"]:
        raise ValueError("Corpus changed")
    if state:
        net.load_state_dict(state["net"])
        info = state["info"]
    else:
        info["before"] = quantities(net, f, segments[1], src_test)
    rows = [r for r in data["qa"] if not r["held"]]
    pages = f.encode([r["page"] for r in rows], 160)
    lengths = torch.tensor([len(r["page"]) for r in rows], device="cuda")
    questions = f.encode(
        [q for lang in QUESTIONS.values() for forms in lang for q in forms]
    )
    qlens = (questions != 0).sum(1)
    langs = torch.tensor([0 if r["lang"] == "en" else 1 for r in rows], device="cuda")
    gold = torch.tensor(
        [[[p, p + len(a) - 1] for p, a in zip(r["pos"], r["answers"])] for r in rows],
        device="cuda",
    )
    for stage, epochs in (("lm", 4), ("qa", 12)):
        if stage == "qa":
            # Preserve the causal model while adapting the query and backward reading paths.
            for m in (net.project, net.forward_gru, net.next_shape):
                m.requires_grad_(False)
        opt = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=0.002
        )
        hist = info.setdefault(stage + "_epochs", [])
        if len(hist) and len(hist) < epochs:
            opt.load_state_dict(state["optimizer"])
        for epoch in range(len(hist), epochs):
            net.train()
            start = time.monotonic()
            gen = torch.Generator(device="cuda").manual_seed(
                SEED + epoch + (200 if stage == "qa" else 0)
            )
            n = len(segments[0]) if stage == "lm" else len(rows) * 2
            order = torch.randperm(n, device="cuda", generator=gen)
            loss_sum = torch.zeros((), device="cuda")
            total = 0
            for ids in order.split(BATCH):
                if stage == "lm":
                    b = segments[0][ids]
                    t = f.targets[b[:, 1:]]
                    loss = F.cross_entropy(
                        net.language(f.features[b[:, :-1]])[0].transpose(1, 2), t
                    )
                else:
                    idx, kind = ids // 2, ids % 2
                    q = (
                        langs[idx] * 6
                        + kind * 3
                        + torch.randint(2, (len(idx),), generator=gen, device="cuda")
                    )
                    scores = net.spans(
                        f.features[pages[idx]],
                        lengths[idx],
                        f.features[questions[q]],
                        qlens[q],
                    )
                    left, right = gold[idx, kind].unbind(1)
                    loss = (
                        F.cross_entropy(scores[:, :, 0], left)
                        + F.cross_entropy(scores[:, :, 1], right)
                    ) / 2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                loss_sum += loss.detach() * len(ids)
                total += len(ids)
            value = float(loss_sum / total)
            elapsed = time.monotonic() - start
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite loss")
            hist.append(dict(epoch=epoch + 1, loss=value, seconds=elapsed))
            print(stage, hist[-1], flush=True)
            if (
                sum(r["seconds"] for r in hist) > 1800
                or torch.cuda.max_memory_allocated() > 12 * 1024**3
            ):
                raise RuntimeError("Resource ceiling exceeded")
            tmp = resume.with_suffix(".tmp")
            torch.save(
                dict(
                    corpus=info["corpus"],
                    net=net.state_dict(),
                    info=info,
                    optimizer=opt.state_dict(),
                ),
                tmp,
            )
            tmp.replace(resume)
        if stage == "lm":
            info["after"] = quantities(net, f, segments[1], src_test)
    checkpoint(net, WEIGHTS / "reader.safetensors")
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    info["weights"] = sha(WEIGHTS / "reader.safetensors")
    info["alphabet"] = sha(WEIGHTS / "alphabet.npy")
    write_json(RESULTS / "fit.json", info)


if __name__ == "__main__":
    with gpu_owner():
        train()
