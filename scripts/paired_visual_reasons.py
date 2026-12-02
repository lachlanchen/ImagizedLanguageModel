"""Matched source interventions on pictured natural English etymology paragraphs."""

import argparse
import copy
import json
import time
import zipfile
from hashlib import sha256
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torch.nn import functional as F

from ilm.visual_lm.natural_reason import (
    ReasonWriter,
    VisualAnswerer,
    crop_word,
    picture,
    read_runs,
    shape,
)
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    MODELS as BASE,
    QUESTION,
    ROOT,
    development,
    digest,
    page,
    records,
    runs,
    silver,
    word,
)
from scripts.test_natural_reason_writer import png, store
from scripts.train_natural_reason_writer import matrix, training_corpus

NAME = "paired_reason_revision"
MODELS = ROOT / "models" / NAME
RESULT = ROOT / "references/evidence" / NAME
CARDS = LABELS.parent
ARCHIVE = ROOT / "publication/ilm-nature/evidence" / (NAME + ".zip")
SEED = 261208


def label_file(split):
    return CARDS / f"causal_edits_{split}.jsonl"


def originals(split):
    if split == "development":
        return development(72, 8)
    seen = {r["family"] for r in records(LABELS)}
    ordered = sorted(
        (r for r in records(DATA) if r["split"] == "train"),
        key=lambda r: sha256(
            ("paired-reason-training-1|" + r["source_sha"]).encode()
        ).digest(),
    )
    chosen = []
    for r in ordered:
        if r["family"] not in seen:
            chosen.append(r)
            seen.add(r["family"])
        if len(chosen) == 36:
            break
    return chosen


def examples(split):
    """Validate both provenance and the single literal edit before rendering."""
    for r, card in zip(originals(split), records(label_file(split)), strict=True):
        assert (r["source_sha"], r["head"]) == (card["source_sha"], card["head"])
        if "exclude" in card:
            continue
        old, new = card["old"], card["new"]
        assert old and new and old != new and r["source"].count(old) == 1
        assert card["original_answer"] != card["edited_answer"]
        yield r, {**r, "source": r["source"].replace(old, new, 1)}, card


def unit(row, target):
    head, body, question = runs(row["head"]), runs(row["source"]), runs(QUESTION)
    return (
        head + body + question,
        [1] * len(head) + [2] * len(body) + [3] * len(question),
        runs(target),
    )


def fit():
    if MODELS.exists() or (RESULT / "fit.json").exists():
        raise FileExistsError("Existing paired-reason model or receipt")
    MODELS.mkdir()
    RESULT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    samples = [(s, r, y) for s, r, y, _ in training_corpus()]
    silver_count = len(samples)
    pairs = list(examples("train"))
    for original, edited, card in pairs:
        samples.extend(
            [
                unit(original, card["original_answer"]),
                unit(edited, card["edited_answer"]),
            ]
        )
    parent = VisualAnswerer.load(BASE, "common")
    atlas = list(parent.atlas)
    key = lambda w: sha256(w).digest()
    atlas += sorted({w for _, _, ys in samples for w in ys} - set(atlas), key=key)
    with zipfile.ZipFile(MODELS / "atlas.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i, w in enumerate(atlas[1:], 1):
            z.writestr(f"{i:06d}.ink", w)
    words = atlas + sorted({w for s, _, _ in samples for w in s} - set(atlas), key=key)
    ids = {w: i for i, w in enumerate(words)}
    feat = torch.from_numpy(np.stack([shape(w) for w in words]))
    source = matrix([[ids[w] for w in s] for s, _, _ in samples], -2)
    regions = matrix([r for _, r, _ in samples], 0)
    target = matrix([[ids[w] for w in ys] + [0] for _, _, ys in samples], -100)
    model = ReasonWriter(len(atlas))
    state = model.state_dict()
    for k, value in parent.net.state_dict().items():
        if k in ("words.weight", "words.bias"):
            state[k][: len(parent.atlas)].copy_(value)
        else:
            state[k].copy_(value)
    model.load_state_dict(state)
    arms = {}
    for arm in ("ordinary", "paired"):
        net = copy.deepcopy(model).train()
        generator = torch.Generator().manual_seed(SEED)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        draw_hash = sha256()
        start = time.monotonic()
        losses = []
        for step in range(600):
            replay = torch.randint(silver_count, (3,), generator=generator)
            families = torch.randint(len(pairs), (9,), generator=generator)
            versions = torch.randint(2, (9,), generator=generator)
            draw_hash.update(torch.cat([replay, families, versions]).numpy().tobytes())
            ix = torch.cat(
                [
                    replay,
                    silver_count + 2 * families + (versions if arm == "paired" else 0),
                ]
            )
            s, y = source[ix], target[ix]
            s = s[:, : int(s.ne(-2).sum(1).max())]
            y = y[:, : int(y.ne(-100).sum(1).max())]
            history = F.pad(y[:, :-1], (1, 0), value=-1)
            enc = net.encode(feat[s.clamp_min(0)], regions[ix, : s.shape[1]])
            vocab, ptr, _ = net.scores(enc, feat[history.clamp_min(0)], history, s)
            hits = s[:, None].eq(y.unsqueeze(-1)) & y.gt(0).unsqueeze(-1)
            pointer = ptr.masked_fill(~hits, -1e9).logsumexp(-1)
            bank = vocab.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            loss = -torch.logaddexp(bank, pointer)[y.ne(-100)].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if (step + 1) % 100 == 0:
                losses.append([step + 1, float(loss.detach())])
                print(arm, losses[-1], flush=True)
        weight = MODELS / (arm + ".safetensors")
        save_file(net.state_dict(), str(weight))
        arms[arm] = dict(
            draws=draw_hash.hexdigest(),
            weights=digest(weight),
            seconds=time.monotonic() - start,
            losses=losses,
        )
    assert arms["paired"]["draws"] == arms["ordinary"]["draws"]
    store(
        RESULT / "fit.json",
        dict(
            arms=arms,
            families=len(pairs),
            replay=silver_count,
            updates=600,
            seed=SEED,
            parameters=sum(p.numel() for p in model.parameters()),
            train_labels=digest(label_file("train")),
            atlas=digest(MODELS / "atlas.zip"),
            parent=digest(BASE / "common.safetensors"),
            source=digest(DATA),
        ),
    )


def evaluate():
    ledger = RESULT / "outputs.json"
    if ARCHIVE.exists() or ledger.exists():
        raise FileExistsError(ARCHIVE)
    torch.set_num_threads(1)
    fit_record = json.loads((RESULT / "fit.json").read_text())
    assert (
        digest(MODELS / "atlas.zip") == fit_record["atlas"]
        and digest(label_file("train")) == fit_record["train_labels"]
    )
    arms = {}
    for arm, rec in fit_record["arms"].items():
        assert digest(MODELS / (arm + ".safetensors")) == rec["weights"]
        arms[arm] = VisualAnswerer.load(MODELS, arm)
    arms["crop"] = VisualAnswerer.load(
        BASE.with_name("visual_suffix_writer"), "crop", atlas_path=BASE / "atlas.zip"
    )
    question = picture(runs(QUESTION))
    lookup = {}

    def add(text):
        for token in text.split():
            w = word(token)
            if w:
                lookup.setdefault(w, set()).add(token)
            if len(token) > 1 and crop_word(w) and crop_word(w) == word(token[:-1]):
                lookup.setdefault(word(token[:-1]), set()).add(token[:-1])

    for r in records(DATA):
        if r["split"] == "train":
            for text in (r["head"], r["source"], silver(r)):
                add(text)
    for r in records(LABELS):
        add(r.get("answer") or "")
    for _, e, c in examples("train"):
        for text in (e["source"], c["original_answer"], c["edited_answer"]):
            add(text)
    add(QUESTION)
    rows, review = [], []
    with zipfile.ZipFile(ARCHIVE.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("question.png", png(question))
        for i, (original, edited, card) in enumerate(examples("development")):
            for ver, r in [("original", original), ("edited", edited)]:
                add(r["source"])
                add(r["head"])
                im = page(r)
                path = f"{i:02d}/{ver}"
                z.writestr(path + "/page.png", png(im))
                replies = {}
                source_runs = runs(r["source"])
                reference = runs(card[ver + "_answer"])
                visible = set(source_runs + runs(r["head"]) + runs(QUESTION))
                for arm, writer in [*arms.items(), ("quotation", None)]:
                    emission, stop = (
                        writer.answer(im, question) if writer else (source_runs, True)
                    )
                    blob = png(picture(emission))
                    readback = [
                        w for line in read_runs(Image.open(BytesIO(blob))) for w in line
                    ]
                    assert readback == emission
                    tokens = []
                    for w in readback:
                        names = lookup.get(w, set())
                        if len(names) != 1:
                            raise ValueError(
                                f"Ambiguous or unknown word image: {names}"
                            )
                        tokens.append(next(iter(names)))
                    h = sha256(blob).hexdigest()
                    rid = sha256((path + h).encode()).hexdigest()[:12]
                    member = path + "/" + arm + ".png"
                    z.writestr(member, blob)
                    support = visible | set(writer.atlas) if writer else visible
                    if arm == "crop":
                        support.update(crop_word(w) for w in visible)
                    continuous = bool(emission) and any(
                        source_runs[j : j + len(emission)] == emission
                        for j in range(len(source_runs))
                    )
                    rows.append(
                        dict(
                            case=i,
                            head=r["head"],
                            version=ver,
                            arm=arm,
                            id=rid,
                            member=member,
                            png=h,
                            stopped=stop,
                            contiguous=continuous,
                            unreachable_reference_words=sum(
                                w not in support for w in reference
                            ),
                        )
                    )
                    replies[rid] = " ".join(tokens)
                review.append(
                    dict(
                        case=i,
                        version=ver,
                        head=r["head"],
                        source=r["source"],
                        fact=card[ver + "_fact"],
                        choices=dict(sorted(replies.items())),
                    )
                )
    ARCHIVE.with_suffix(".tmp").replace(ARCHIVE)
    store(RESULT / "blind.json", review)
    store(
        ledger,
        dict(
            entries=rows,
            archive=digest(ARCHIVE),
            review=digest(RESULT / "blind.json"),
            development_labels=digest(label_file("development")),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["fit", "evaluate"])
    command = parser.parse_args().task
    (fit if command == "fit" else evaluate)()
