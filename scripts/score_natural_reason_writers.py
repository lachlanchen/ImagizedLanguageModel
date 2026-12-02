"""Recount both blinded panels and bind the original visual answers for replay."""

import json
from io import BytesIO
from pathlib import Path
from shutil import copyfile
import zipfile

import numpy as np
from PIL import Image
from ilm.visual_lm.natural_reason import read_runs
from scripts.natural_reason_data import (
    MODELS,
    ROOT,
    SEED,
    development,
    digest,
    runs,
    silver,
)
from scripts.test_natural_reason_writer import store

PUB = ROOT / "publication/ilm-nature/evidence"


def score(name):
    folder = ROOT / "references/evidence" / name
    work = ROOT / "artifacts" / name
    dest = folder / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    ledger = json.loads((folder / "outputs.json").read_text())
    review = json.loads((folder / "blind_readings.json").read_text())
    assert ledger["blind"] == review["source_sha"] == digest(work / "blind.json")
    assert digest(work / "emissions.zip") == ledger["archive"]
    archive = PUB / (name + "_outputs.zip")
    if archive.exists() and digest(archive) != ledger["archive"]:
        raise FileExistsError(archive)
    copyfile(work / "emissions.zip", archive)
    second = name == "visual_reason_passage_v1"
    arms = {}
    grades = {}
    select = {}
    with zipfile.ZipFile(archive) as z:
        for arm in sorted({r["arm"] for r in ledger["entries"]}):
            rows = [r for r in ledger["entries"] if r["arm"] == arm]
            assert len(rows) == len({r["family"] for r in rows}) == 24
            quality = []
            lengths = []
            exact = 0
            for r in rows:
                data = z.read(r["member"])
                from hashlib import sha256

                assert sha256(data).hexdigest() == r["png"]
                with Image.open(BytesIO(data)) as im:
                    words = [w for line in read_runs(im) for w in line]
                assert len(words) == r.get("answer_words", r.get("word_images"))
                quality.append(review["ratings"][r["head"]]["grades"][r["review_id"]])
                if second and r["sentences"] > 1:
                    lengths.append(len(words) / r["source_words"])
                exact += int(r["exact_sentence"] if second else r["exact_span"])
            grades[arm] = np.array(quality)
            arms[arm] = dict(
                full=quality.count(2),
                partial=quality.count(1),
                unusable=quality.count(0),
                stopped=sum(r["stopped"] for r in rows),
                exact_reference=exact,
            )
            if second:
                arms[arm].update(
                    multi=len(lengths),
                    multi_median_fraction=float(np.median(lengths)),
                    whole_paragraph=sum(
                        r["predicted"] == [0, r["source_words"] - 1] for r in rows
                    ),
                    multi_complete=sum(
                        g == 2 for r, g in zip(rows, quality) if r["sentences"] > 1
                    ),
                )
            select[arm] = [
                rows[i]["member"]
                for i in dict.fromkeys(
                    [0]
                    + [
                        next(i for i, v in enumerate(quality) if v == g)
                        for g in (0, 2)
                        if g in quality
                    ]
                )
            ]
    a, b = ("contextual", "minimal") if second else ("editorial", "source")
    diff = (grades[a] == 2).astype(int) - (grades[b] == 2)
    draws = np.random.default_rng(SEED).integers(0, 24, size=(20000, 24))
    ci = np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist()
    result = dict(
        arms=arms,
        delta_count=int(diff.sum()),
        paired_95=ci,
        selected_examples=select,
        archive=ledger["archive"],
        blind_review=digest(folder / "blind_readings.json"),
    )
    if second:
        wins = arms["contextual"]
        result.update(
            complete_rule=bool(wins["full"] >= 12 and diff.sum() >= 4 and ci[0] > 0),
            compression_rule=bool(
                wins["full"] >= arms["paragraph"]["full"] - 2
                and wins["multi_median_fraction"] <= 0.8
            ),
        )
    else:
        with zipfile.ZipFile(MODELS / "atlas.zip") as z:
            atlas = {z.read(k) for k in z.namelist()}
        final_missing_source = final_unreachable = any_unreachable = 0
        for r in development():
            source = set(runs(r["head"]) + runs(r["source"]))
            from scripts.natural_reason_data import QUESTION

            source.update(runs(QUESTION))
            ys = runs(silver(r))
            final_missing_source += ys[-1] not in source
            final_unreachable += ys[-1] not in source and ys[-1] not in atlas
            any_unreachable += any(w not in source and w not in atlas for w in ys)
        result.update(
            complete_rule=bool(
                arms["editorial"]["full"] >= 12 and diff.sum() >= 4 and ci[0] > 0
            ),
            silver_terminal_absent_on_input=final_missing_source,
            silver_terminal_unreachable=final_unreachable,
            any_silver_word_unreachable=any_unreachable,
        )
    store(dest, result)
    return result


if __name__ == "__main__":
    for name in ("natural_reason_writer_v1", "visual_reason_passage_v1"):
        print(name, score(name)["paired_95"])
