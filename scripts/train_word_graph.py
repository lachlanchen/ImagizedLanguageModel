"""Adapt the dictionary ILM to the private book release and train matched visual graph readers."""

import json
from collections import Counter
import time

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from ilm.visual_lm.dictionary_stream import DictionaryStream
from ilm.visual_lm.word_graph import GraphReader, field
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import WEIGHTS, tile
from scripts.etym.word_graph import MODEL, PROMPTS, RESULT, SEED, WORK
from scripts.train_dictionary_parts import write_json
from scripts.train_dictionary_stream import checkpoint
from scripts.train_span_choice import gpu_owner


class Optics:
    def __init__(self, data, language):
        texts = {r[k] for r in data["triples"] for k in ("head", "target")}
        texts.update(q for forms in PROMPTS.values() for q in forms)
        self.texts = sorted(texts)
        self.ids = {s: i for i, s in enumerate(self.texts)}
        chars = set("".join(s for s in texts if not s.startswith("@ink/")))
        chars.update(
            "".join(s for rows in data["windows"].values() for _, _, s in rows)
        )
        self.keys = {c: i + 1 for i, c in enumerate(sorted(chars))}
        self.ink = [np.zeros((32, 32), np.uint8)] + [tile(c) for c in sorted(chars)]
        with np.load(WORK / "historic.npz") as z:
            for k, img in zip(z["keys"], z["ink"]):
                self.keys[str(k)] = len(self.ink)
                self.ink.append(img)
        self.ink = np.stack(self.ink)
        with torch.no_grad():
            self.eye = torch.cat(
                [
                    language.optical(a.cuda())
                    for a in torch.from_numpy(self.ink).split(256)
                ]
            )

    def seq(self, s):
        return [self.keys[s]] if s.startswith("@ink/") else [self.keys[ch] for ch in s]

    def pack(self, rows, width=None):
        seq = [self.seq(s) for s in rows]
        width = width or max(map(len, seq))
        arr = np.zeros((len(seq), width), np.int32)
        for i, r in enumerate(seq):
            arr[i, : len(r)] = r
        return torch.from_numpy(arr).long().cuda(), torch.tensor(
            list(map(len, seq)), device="cuda"
        )

    @torch.inference_mode()
    def fields(self, net):
        blocks = []
        for i in range(0, len(self.texts), 192):
            ids, n = self.pack(self.texts[i : i + 192])
            blocks.append(field(net, self.eye[ids], n))
        return torch.cat(blocks)


def adapt_language(data, o, net):
    bank = np.load(WEIGHTS / "alphabet.npy")
    lookup = {b.tobytes(): j for j, b in reversed(list(enumerate(bank)))}
    labeling = torch.tensor(
        [-100] + [lookup.get(a.tobytes(), -100) for a in o.ink[1:]], device="cuda"
    )
    sets = {
        k: o.pack([s for _, _, s in rows], 65)[0] for k, rows in data["windows"].items()
    }

    @torch.inference_mode()
    def measure():
        net.eval()
        val = Counter()
        for b in sets["development"].split(160):
            t = labeling[b[:, 1:]]
            logits = net.language(o.eye[b[:, :-1]])[0]
            val["n"] += int((t != -100).sum())
            val["positions"] += int((b[:, 1:] != 0).sum())
            val["nats"] += float(
                F.cross_entropy(logits.transpose(1, 2), t, reduction="sum")
            )
        return dict(
            n=val["n"],
            positions=val["positions"],
            bits=val["nats"] / val["n"] / np.log(2),
        )

    before = measure()
    losses = []
    opt = torch.optim.AdamW(
        list(net.project.parameters())
        + list(net.forward_gru.parameters())
        + list(net.next_shape.parameters()),
        lr=0.0007,
    )
    start = time.monotonic()
    for epoch in range(2):
        net.train()
        total = 0.0
        n = 0
        for ix in torch.randperm(len(sets["train"]), device="cuda").split(128):
            b = sets["train"][ix]
            t = labeling[b[:, 1:]]
            positions = int((t != -100).sum())
            if not positions:
                continue
            loss = F.cross_entropy(net.language(o.eye[b[:, :-1]])[0].transpose(1, 2), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            total += float(loss.detach()) * positions
            n += positions
        losses.append(dict(loss=total / n, positions=n))
    after = measure()
    check(start)
    checkpoint(net, MODEL / "language.safetensors")
    return dict(
        before=before,
        after=after,
        epochs=losses,
        seconds=time.monotonic() - start,
        weights=sha(MODEL / "language.safetensors"),
    )


def check(start):
    if (
        time.monotonic() - start > 1800
        or torch.cuda.max_memory_allocated() > 12 * 1024**3
    ):
        raise RuntimeError("Registered resource ceiling exceeded")


def fit_graph(rows, o, fields, aux):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = GraphReader().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    names = sorted(PROMPTS)
    ids = {s: i for i, s in enumerate(names)}
    prompts = torch.tensor(
        [[o.ids[q] for q in PROMPTS[s]] for s in names], device="cuda"
    )
    train = [r for r in rows if r["split"] == "train"]
    buckets = {
        s: np.array([i for i, r in enumerate(train) if r["src"] == s])
        for s in sorted({r["src"] for r in train})
    }
    tens = torch.tensor(
        [[o.ids[r["head"]], ids[r["rel"]], o.ids[r["target"]]] for r in train],
        device="cuda",
    )
    losses = []
    start = time.monotonic()
    for epoch in range(16):
        order = np.concatenate(
            [
                rng.choice(
                    a,
                    max(map(len, buckets.values())),
                    replace=len(a) < max(map(len, buckets.values())),
                )
                for a in buckets.values()
            ]
        )
        rng.shuffle(order)
        total = np.zeros(2)
        for idx in torch.as_tensor(order, device="cuda").split(192):
            s, r, t = tens[idx].unbind(1)
            choices = torch.randint(1, 3, (len(idx),), device="cuda")
            q = fields[prompts[r, choices]]
            canonical = fields[prompts[r, 0]]
            candidates = net.targets(fields[t])
            # Every observed alternative in this batch for the same subject and relation is positive.
            same = (s[:, None] == s) & (r[:, None] == r)
            positive = (same.float() @ (t[:, None] == t).float()) > 0

            def ranks(requests):
                logits = (net.query(fields[s], requests) @ candidates.T) * 14
                return (
                    logits.logsumexp(-1)
                    - logits.masked_fill(~positive, -torch.inf).logsumexp(-1)
                ).mean()

            fact = (ranks(q) + ranks(canonical)) / 2
            link = F.cross_entropy(
                net.relation(q) @ net.relation(fields[prompts[:, 0]]).T * 14, r
            )
            loss = fact + int(aux) * link
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            total += np.array([float(fact.detach()), float(link.detach())]) * len(idx)
        check(start)
        losses.append((total / len(order)).tolist())
        print("relation supervision", aux, "epoch", epoch + 1, losses[-1], flush=True)
    name = "linked" if aux else "plain"
    checkpoint(net, MODEL / (name + ".safetensors"))
    return dict(
        epoch_losses=losses,
        positions_per_epoch=len(order),
        seconds=time.monotonic() - start,
        weights=sha(MODEL / (name + ".safetensors")),
    )


def main():
    MODEL.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((RESULT / "inventory.json").read_text())
    if sha(WORK / "corpus.json") != inventory["corpus"]:
        raise RuntimeError("Changed data")
    data = json.loads((WORK / "corpus.json").read_text())
    net = DictionaryStream(512).cuda()
    net.load_state_dict(load_file(str(WEIGHTS / "reader.safetensors")))
    torch.manual_seed(SEED)
    o = Optics(data, net)
    lp = RESULT / "language.json"
    if not lp.exists():
        write_json(lp, adapt_language(data, o, net))
    assert sha(MODEL / "language.safetensors") == json.loads(lp.read_text())["weights"]
    net.load_state_dict(load_file(str(MODEL / "language.safetensors")))
    net.eval()
    features = o.fields(net)
    np.save(WORK / "fields.npy", features.cpu().numpy(), allow_pickle=False)
    write_json(WORK / "forms.json", o.texts)
    for aux, name in [(False, "plain"), (True, "linked")]:
        dest = RESULT / (name + ".json")
        if not dest.exists():
            receipt = fit_graph(data["triples"], o, features, aux)
            receipt.update(
                gpu=torch.cuda.get_device_name(),
                peak_bytes=torch.cuda.max_memory_allocated(),
                corpus=inventory["corpus"],
            )
            write_json(dest, receipt)


if __name__ == "__main__":
    if (RESULT / "linked.json").exists():
        raise FileExistsError("Completed fits exist")
    with gpu_owner():
        main()
