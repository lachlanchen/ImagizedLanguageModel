"""Evaluate trained visual quotations and the previous independent free writer on fresh families."""

from collections import defaultdict
from hashlib import sha256
import json
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from ilm.visual_lm.natural_reason import VisualAnswerer, picture, read_runs
from ilm.visual_lm.reason_passage import PassageReader
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    MODELS as FREE_MODEL,
    QUESTION,
    development,
    digest,
    page,
    records,
    runs,
    silver,
    word,
)
from scripts.train_reason_passages import MODELS, RESULT, WORK, gold
from scripts.test_natural_reason_writer import png, store


def evaluate():
    WORK.mkdir(parents=True, exist_ok=True)
    dest = WORK / "emissions.zip"
    if dest.exists() or (RESULT / "outputs.json").exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    fit = json.loads((RESULT / "fit.json").read_text())
    assert digest(DATA) == fit["source"]
    heads = {arm: PassageReader(MODELS / (arm + ".npz")) for arm in fit["arms"]}
    for arm, h in fit["arms"].items():
        assert h == digest(MODELS / (arm + ".npz"))
    writer = VisualAnswerer.load(FREE_MODEL, "editorial")
    spell = defaultdict(set)

    def index(t):
        for s in t.split():
            spell[word(s)].add(s)

    for r in records(DATA):
        if r["split"] == "train":
            index(silver(r))
    for r in records(LABELS):
        if r["answer"]:
            index(r["answer"])
    index(QUESTION)
    q = picture(runs(QUESTION))
    previous = {r["family"] for r in development()}
    items = development(24, 24)
    assert len(items) == 24 and not previous.intersection(r["family"] for r in items)
    outputs, blind = [], []
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        z.writestr("question.png", png(q))
        for i, r in enumerate(items):
            index(r["source"])
            index(r["head"])
            index(silver(r))
            p = page(r)
            z.writestr(f"{i:02d}/page.png", png(p))
            body = [w for line in read_runs(p)[1:] for w in line]
            short, sentence, n = gold(r)
            a, b = sentence
            answers = {
                arm: (words, True, interval)
                for arm, reader in heads.items()
                for words, interval in [reader.answer(p, q)]
            }
            free, stopped = writer.answer(p, q)
            answers.update(
                editorial=(free, stopped, None),
                span=(runs(silver(r)), True, None),
                sentence=(body[a : b + 1], True, sentence),
                paragraph=(body, True, (0, len(body) - 1)),
            )
            choices = {}
            for arm, (words, stop, interval) in answers.items():
                im = picture(words)
                decoded = [w for line in read_runs(im) for w in line]
                assert words == decoded and all(len(spell[w]) == 1 for w in decoded)
                blob = png(im)
                h = sha256(blob).hexdigest()
                cid = sha256((r["source_sha"] + h).encode()).hexdigest()[:16]
                member = f"{i:02d}/{arm}.png"
                z.writestr(member, blob)
                choices[cid] = dict(
                    id=cid, answer=" ".join(next(iter(spell[w])) for w in decoded)
                )
                outputs.append(
                    dict(
                        case=i,
                        head=r["head"],
                        family=r["family"],
                        source_sha=r["source_sha"],
                        arm=arm,
                        member=member,
                        png=h,
                        review_id=cid,
                        stopped=stop,
                        answer_words=len(words),
                        source_words=len(body),
                        sentences=n,
                        short=list(short),
                        sentence=list(sentence),
                        predicted=interval,
                        exact_sentence=words == body[a : b + 1],
                    )
                )
            blind.append(
                dict(
                    head=r["head"],
                    source=r["source"],
                    answers=sorted(choices.values(), key=lambda x: x["id"]),
                )
            )
    dest.with_suffix(".tmp").replace(dest)
    store(WORK / "blind.json", blind)
    store(
        RESULT / "outputs.json",
        dict(
            entries=outputs,
            blind=digest(WORK / "blind.json"),
            archive=digest(dest),
            weights=fit["arms"],
            free=digest(FREE_MODEL / "editorial.safetensors"),
        ),
    )


if __name__ == "__main__":
    evaluate()
