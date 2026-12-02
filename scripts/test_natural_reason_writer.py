"""Freeze all freely emitted PNGs and prepare a blinded source-fidelity reading."""

from collections import defaultdict
from hashlib import sha256
import json
import time
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO

import torch
from ilm.visual_lm.natural_reason import VisualAnswerer, crop_word, picture, read_runs
from scripts.natural_reason_data import (
    DATA,
    LABELS,
    MODELS,
    QUESTION,
    RESULT,
    WORK,
    development,
    digest,
    page,
    records,
    runs,
    silver,
    word,
)


def store(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def png(image):
    with BytesIO() as f:
        image.save(f, format="PNG")
        return f.getvalue()


def evaluate(suffix=False):
    work = WORK.with_name("visual_suffix_writer_v1") if suffix else WORK
    result = RESULT.with_name("visual_suffix_writer_v1") if suffix else RESULT
    models = MODELS.with_name("visual_suffix_writer") if suffix else MODELS
    dest = work / "emissions.zip"
    if dest.exists() or (result / "outputs.json").exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    receipt = json.loads((result / "fit.json").read_text())
    if not suffix:
        assert (
            digest(DATA) == receipt["source_sha"]
            and digest(LABELS) == receipt["labels_sha"]
        )
    else:
        assert digest(MODELS / "common.safetensors") == receipt["parent"]
    assert digest(MODELS / "atlas.zip") == receipt["atlas"]
    writers = {}
    for arm, info in receipt["arms"].items():
        assert digest(models / (arm + ".safetensors")) == info["weights"]
        writers[arm] = VisualAnswerer.load(models, arm, atlas_path=MODELS / "atlas.zip")
    if suffix:
        from ilm.visual_lm.reason_passage import PassageReader

        passage = PassageReader(
            MODELS.with_name("visual_reason_passage") / "contextual.npz"
        )
        writers["common"] = VisualAnswerer.load(MODELS, "common")
    arms = list(writers) + ["span"] + (["contextual"] if suffix else [])
    question = picture(runs(QUESTION))
    meanings = defaultdict(set)

    def index(text):
        for s in text.split():
            meanings[word(s)].add(s)
            if suffix and len(s) > 1 and crop_word(word(s)) == word(s[:-1]):
                meanings[word(s[:-1])].add(s[:-1])

    # Pixel-to-spelling readback is used only to prepare the blind review.
    for r in records(DATA):
        if r["split"] == "train":
            index(r["head"])
            index(r["source"])
            index(silver(r))
    for r in records(LABELS):
        if r.get("answer"):
            index(r["answer"])
    index(QUESTION)
    outputs, blind, latent_collisions = [], [], set()
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        z.writestr("question.png", png(question))
        for i, r in enumerate(development(48 if suffix else 0, 24)):
            index(r["head"])
            index(r["source"])
            index(silver(r))
            src = page(r)
            z.writestr(f"{i:02d}/page.png", png(src))
            choices = {}
            target = runs(silver(r))
            supported = set(writers["common"].atlas)
            supported.update(
                w for line in read_runs(src) + read_runs(question) for w in line
            )
            for arm in arms:
                start = time.perf_counter()
                words, stop = (
                    writers[arm].answer(src, question)
                    if arm in writers
                    else (target, True)
                )
                if arm == "contextual":
                    words, _ = passage.answer(src, question)
                elapsed = time.perf_counter() - start
                image = picture(words)
                decoded = [w for line in read_runs(image) for w in line]
                if words != decoded:
                    raise ValueError("PNG readback changed word ink")
                blob = png(image)
                h = sha256(blob).hexdigest()
                cid = sha256((r["source_sha"] + h).encode()).hexdigest()[:16]
                member = f"{i:02d}/{arm}.png"
                z.writestr(member, blob)
                for w in decoded:
                    if len(meanings[w]) != 1:
                        latent_collisions.add(tuple(sorted(meanings[w])))
                text = " ".join(sorted(meanings[w])[0] for w in decoded)
                choices[cid] = dict(id=cid, answer=text)
                outputs.append(
                    dict(
                        case=i,
                        head=r["head"],
                        source_sha=r["source_sha"],
                        family=r["family"],
                        arm=arm,
                        png=h,
                        member=member,
                        stopped=stop,
                        word_images=len(words),
                        review_id=cid,
                        exact_span=words == target,
                        new_support_positions=[
                            j for j, w in enumerate(words) if w not in supported
                        ],
                        seconds=elapsed,
                    )
                )
            blind.append(
                dict(
                    head=r["head"],
                    question=QUESTION,
                    source=r["source"],
                    answers=sorted(choices.values(), key=lambda a: a["id"]),
                )
            )
    dest.with_suffix(".tmp").replace(dest)
    store(work / "blind.json", blind)
    store(
        result / "outputs.json",
        dict(
            entries=outputs,
            archive=digest(dest),
            blind=digest(work / "blind.json"),
            ambiguous_readbacks=sorted(latent_collisions),
            model=digest(result / "fit.json"),
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", action="store_true")
    evaluate(suffix=parser.parse_args().suffix)
