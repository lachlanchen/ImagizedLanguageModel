"""Fit matched single- and repeated-read writers to original English etymology sentences."""

from functools import lru_cache
import gzip
import json
import time
import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from ilm.visual_lm.origin_prose import OriginProseWriter, cell_densities, field_summary
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import tile
from scripts.prepare_pictured_origin_prose import OUT, WORK, MODEL, KEYS, SEED, mentions
from scripts.train_dictionary_parts import write_json
from scripts.train_span_choice import gpu_owner

QUESTIONS = (
    (
        "Tell me the origin of this word.",
        "Explain its etymology.",
        "Write the origin using its earlier form and language.",
        "Where does this word come from? Give a complete account.",
        "Give both the earlier word and its language.",
    ),
    (
        "Give the earlier form.",
        "Which historical word is the ancestor?",
        "What was the donor term?",
        "Write the word it comes from.",
    ),
    (
        "Give the donor language.",
        "What was the language of origin?",
        "Name the original tongue.",
        "Which language supplied the word?",
    ),
)


def records(split):
    with gzip.open(WORK / (split + ".jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f]


@lru_cache(None)
def density(ch):
    return cell_densities(tile(ch)[None])[0]


def reading(text):
    return field_summary([] if not text else np.stack([density(c) for c in text]))


def prepare(rows):
    vocab = sorted({c for r in rows for c in r["text"]})
    atlas = []
    lookup = {}
    codes = {}
    for c in vocab:
        pix = tile(c)
        blob = pix.tobytes()
        if blob not in lookup:
            lookup[blob] = len(atlas) + 1
            atlas.append(pix)
        codes[c] = lookup[blob]
    n = 1 + len(atlas)
    paths = {arm: [] for arm in ("repeated", "once")}
    first = []
    for r in rows:
        text, vs = r["text"], r["values"]
        spans = sorted((mentions(text, v)[0].span(), j) for j, v in enumerate(vs[:2]))
        first.append(spans[0][1])
        for arm in paths:
            at = 0
            seq = []
            for (start, end), j in spans:
                seq.extend(codes[c] for c in text[at:start])
                if arm == "repeated" or j == first[-1]:
                    seq.append(n + j)
                else:
                    seq.extend(codes[c] for c in text[start:end])
                at = end
            seq.extend(codes[c] for c in text[at:])
            seq.append(0)
            paths[arm].append(seq)

    def mat(seqs):
        a = np.full((len(seqs), max(map(len, seqs))), -100, np.int16)
        for i, seq in enumerate(seqs):
            a[i, : len(seq)] = seq
        return torch.from_numpy(a).cuda()

    texts = sorted({v for r in rows for v in r["values"]})
    index = {v: i for i, v in enumerate(texts)}
    return dict(
        atlas=torch.from_numpy(np.stack(atlas)),
        paths={k: mat(v) for k, v in paths.items()},
        first=torch.tensor(first, device="cuda"),
        pages=torch.tensor(
            [[index[v] for v in r["values"]] for r in rows], device="cuda"
        ),
        valid=torch.tensor(
            [[bool(v) for v in r["values"]] for r in rows], device="cuda"
        ),
        features=torch.from_numpy(np.stack([reading(t) for t in texts])).cuda(),
    )


def fit(arm, d):
    receipt = OUT / (arm + ".json")
    if receipt.exists():
        raise FileExistsError(receipt)
    torch.manual_seed(SEED)
    net = OriginProseWriter(d["atlas"], arm == "repeated").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    key = torch.from_numpy(np.stack([reading(k) for k in KEYS])).cuda()
    qs = torch.from_numpy(
        np.stack([reading(s) for group in QUESTIONS for s in group])
    ).cuda()

    def randint(upper, size):
        return torch.randint(upper, size, device="cuda", generator=gen)

    b = 64
    cap = net.copy_start
    torch.cuda.reset_peak_memory_stats()
    clock = time.monotonic()
    logs = []
    for step in range(1, 1601):
        ix = randint(len(d["pages"]), (b,))
        # Half of the minibatch receives an open request, a quarter each the two specific requests.
        kind = randint(4, (b,)).sub(1).clamp_min(0)
        qid = torch.where(
            kind == 0, randint(5, (b,)), 5 + (kind - 1) * 4 + randint(4, (b,))
        )
        perm = torch.rand((b, 4), device="cuda", generator=gen).argsort(1)
        reverse = perm.argsort(1)
        values = d["pages"][ix].gather(1, perm)
        valid = d["valid"][ix].gather(1, perm)
        first = torch.where(kind == 0, d["first"][ix], kind - 1)
        chosen = reverse.gather(1, first[:, None]).flatten()
        target = d["paths"][arm][ix].long()
        singles = kind != 0
        target[singles] = -100
        target[singles, 0] = cap + kind[singles] - 1
        target[singles, 1] = 0
        copies = target >= cap
        target = torch.where(
            copies, cap + reverse.gather(1, (target - cap).clamp(0, 3)), target
        )
        length = int((target != -100).sum(1).max())
        target = target[:, :length]
        history = F.pad(target[:, :-1].clamp_min(0), (1, 0), value=net.start)
        memory, location = net.encode(
            qs[qid], key[perm], d["features"][values], valid, chosen
        )
        logits, _ = net.decode(memory, history)
        token = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        # Balance questions rather than allowing long source sentences to suppress direct requests.
        loss = (token.sum(1) / (target != -100).sum(1)).mean() + 0.25 * F.cross_entropy(
            location, chosen
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 200 == 0:
            logs.append(float(loss.detach()))
            print(arm, step, logs[-1], flush=True)
            if (
                time.monotonic() - clock > 1800
                or torch.cuda.max_memory_allocated() > 12 * 1024**3
            ):
                raise RuntimeError("Resource ceiling exceeded")
    ckpt = MODEL / (arm + ".safetensors")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        str(ckpt),
        metadata={"access": arm},
    )
    write_json(
        receipt,
        dict(
            weights=sha(ckpt),
            seconds=time.monotonic() - clock,
            peak_bytes=torch.cuda.max_memory_allocated(),
            steps=1600,
            presentations=102400,
            parameters=sum(p.numel() for p in net.parameters()),
            literal_cells=len(net.atlas),
            gpu=torch.cuda.get_device_name(),
            losses=logs,
        ),
    )


def main():
    rec = json.loads((OUT / "data.json").read_text())
    assert sha(WORK / "train.jsonl.gz") == rec["splits"]["train"]["sha256"]
    if (OUT / "repeated.json").exists():
        raise FileExistsError("Completed comparison")
    MODEL.mkdir(parents=True, exist_ok=True)
    with gpu_owner():
        d = prepare(records("train"))
        for arm in ("once", "repeated"):
            if not (OUT / (arm + ".json")).exists():
                fit(arm, d)


if __name__ == "__main__":
    main()
