"""Train the pictured finite-clause reader and compare four free writing decisions."""

import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np

from ilm.visual_lm.discourse_actions import WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.reviewed_span_choice import ReviewedWriter
from scripts.etym.prepare_finite_subjects import PUBLIC, WORK
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.evaluate_visual_clause_split import Readback
from scripts.fit_reviewed_span_choice import WEIGHTS as CHOOSER, spellings
from scripts.fit_visual_spans import Images, MANIFEST
from scripts.natural_reason_data import runs
from scripts.review_span_choices import PUBLIC as PREVIOUS, corpus, read, review_id
from scripts.train_discourse_twins import DATA, ROOT, digest, save_json, single_owner

WEIGHTS = ROOT / "models/finite_subject_writer/reader.npz"
SETTINGS = ROOT / "references/finite_subject_fit_registration.md"
ARMS = ("parent", "reviewed", "pooled", "ordered")


def optical_training():
    native = WORK / "pictured_training.zip"
    if digest(native) != read(PUBLIC / "preparation.json")["native"]:
        raise ValueError("Treebank changed")
    with ZipFile(native) as a:
        tiles = [
            g.tobytes()
            for g in np.load(BytesIO(a.read("glyphs.npy")), allow_pickle=False)
        ]
        words = list(map(json.loads, a.read("words.jsonl").splitlines()))
        rows = list(map(json.loads, a.read("rows.jsonl").splitlines()))
    return rows, words, tiles


def reserve():
    out = PUBLIC / "held_sources.json"
    if out.exists():
        raise FileExistsError(out)
    rows, words, tiles = optical_training()
    index = WordImages(DATA)

    def native_id(w, palette):
        return index.read_word(b"".join(palette[i] for i in w))

    aux = [native_id(w, tiles) for w in words]
    excluded = {tuple(aux[w] for w in r["w"]) for r in rows}
    pairs, palette = corpus()
    excluded.update(tuple(native_id(w, palette) for w in r["source"]) for r in pairs)
    prev = {r["family"] for r in read(PREVIOUS / "held_emissions.json")}
    if max(prev) != 33055:
        raise ValueError("Unexpected earlier held boundary")
    selected = {}
    with (DATA / "train.jsonl").open("rb") as src:
        for i, raw in enumerate(src):
            r = json.loads(raw)
            if r["id"] != i:
                raise ValueError("Upstream order changed")
            ids = tuple(r["src"])
            if i < 32768 or i in prev:
                excluded.add(ids)
            elif i < 33024:
                excluded.update((ids, tuple(r["twin_src"])))
            elif i >= 33056 and ids not in excluded:
                selected[i] = ids
                excluded.add(ids)
                if len(selected) == 32:
                    break
    if len(selected) != 32:
        raise ValueError("New source panel incomplete")
    save_json(
        out,
        dict(
            sources=[dict(family=k, src=v) for k, v in selected.items()],
            data=MANIFEST,
            preparation=digest(PUBLIC / "preparation.json"),
            registration=digest(SETTINGS),
            previous=digest(PREVIOUS / "held_emissions.json"),
        ),
    )
    print("Reserved", len(selected), "new pictured sources")


def fit():
    from ilm.visual_lm.finite_subject import FiniteSubject
    from ilm.visual_lm.finite_clause_writer import FiniteClauseWriter

    dest = PUBLIC / "fit.json"
    if dest.exists():
        raise FileExistsError(dest)
    start = monotonic()
    reserved = read(PUBLIC / "held_sources.json")
    if (
        reserved["registration"] != digest(SETTINGS)
        or digest(DATA / "manifest.json") != MANIFEST
    ):
        raise ValueError("Changed model or source registration")
    rows, words, tiles = optical_training()
    ts = monotonic()
    reader = FiniteSubject.fit(rows, words, tiles)
    fit_time = monotonic() - ts
    prior = ReviewedWriter(CHOOSER)
    held = {r["family"]: r["src"] for r in reserved["sources"]}
    index = WordImages(DATA)
    originals = spellings(held)
    decode = Readback([dict(text=v) for v in originals.values()])
    choices = []
    panel = {}
    with TemporaryDirectory(dir=WORK) as td:
        stage = Path(td)
        reader.save(stage / "reader.npz")
        restored = FiniteSubject.load(stage / "reader.npz")
        deployment = FiniteClauseWriter(stage / "reader.npz", CHOOSER)

        @lru_cache(maxsize=4096)
        def posterior(clause, order):
            original = reader.posterior(clause, ordered=order)
            replay = restored.posterior(clause, ordered=order)
            if (
                not np.isfinite(original)
                or not 0 <= original <= 1 + 1e-12
                or abs(original - replay) > 1e-11
            ):
                raise ArithmeticError("Restored probability disagrees")
            return float(np.clip(original, 0, 1))

        with ZipFile(stage / "answers.zip", "w") as a:
            imgs = Images(a)
            for family, src in held.items():
                source = [index.word_ink(w) for w in src]
                if runs(originals[family]) != source:
                    raise ValueError("Source ink differs")
                page = picture(source)
                ids, ink = prior.encode_page(page)
                plans, best, probs = prior.model.choose(prior.parent.grammar, ids)
                base = np.log(probs).sum(1)
                options = []
                emit = []
                for i, (rule, groups) in enumerate(plans):
                    pictured = [tuple(ink[w] for w in g) for g in groups]
                    post = [
                        [posterior(g, order) for g in pictured]
                        for order in (False, True)
                    ]
                    options.append(
                        dict(
                            rule=rule,
                            base=float(base[i]),
                            pooled=post[0],
                            ordered=post[1],
                        )
                    )
                    emit.append(pictured)
                called = {"parent": 0, "reviewed": best}
                for label in ("pooled", "ordered"):
                    called[label] = int(
                        np.argmax(
                            [
                                c["base"] + np.log(np.maximum(0.001, c[label])).sum()
                                for c in options
                            ]
                        )
                    )
                row = dict(
                    family=family, source=imgs.add(page), candidates=options, arms={}
                )
                for arm, i in called.items():
                    groups = emit[i]
                    h = imgs.add(render_answer(groups))
                    raw = read_answer(a.read(h + ".png"))
                    if raw != list(map(list, groups)):
                        raise ValueError("Free image boundaries changed")
                    if arm in ("parent", "reviewed"):
                        deployed = (prior.parent if arm == "parent" else prior).answer(
                            page
                        )[0]
                        if imgs.add(deployed) != h:
                            raise ValueError("Frozen parent changed")
                    else:
                        deployed, chosen_rule = deployment.answer(
                            page, ordered=arm == "ordered"
                        )
                        if imgs.add(deployed) != h or chosen_rule != options[i]["rule"]:
                            raise ValueError("Deployed finite-clause writer disagrees")
                    label = review_id(family, h)
                    row["arms"][arm] = dict(id=label, image=h, option=i)
                    panel[label] = dict(
                        id=label,
                        source=originals[family],
                        answer=decode.decode(raw, originals[family]),
                    )
                choices.append(row)
        elapsed = monotonic() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if elapsed > 600 or rss >= 4 * 2**30:
            raise RuntimeError("Registered resource limit exceeded")
        save_json(stage / "panel.json", sorted(panel.values(), key=lambda r: r["id"]))
        save_json(stage / "emissions.json", choices)
        WEIGHTS.parent.mkdir(exist_ok=True)
        if WEIGHTS.exists() and digest(WEIGHTS) != digest(stage / "reader.npz"):
            raise ValueError("Conflicting fit")
        (stage / "reader.npz").replace(WEIGHTS)
        files = {
            n: digest(stage / n)
            for n in ("panel.json", "emissions.json", "answers.zip")
        }
        for n in files:
            (stage / n).replace(PUBLIC / n)
        save_json(
            dest,
            dict(
                training=len(rows),
                training_words=sum(len(r["w"]) for r in rows),
                held=len(held),
                masked=len(panel),
                weights=digest(WEIGHTS),
                chooser=digest(CHOOSER),
                settings=digest(SETTINGS),
                roster=digest(PUBLIC / "held_sources.json"),
                files=files,
                fit_seconds=fit_time,
                seconds=elapsed,
                peak_rss=rss,
                changes={
                    arm: sum(
                        r["arms"][arm]["option"] != r["arms"]["reviewed"]["option"]
                        for r in choices
                    )
                    for arm in ARMS
                },
            ),
        )
        print(json.dumps(read(dest), indent=2))


def freeze():
    ids = {row["id"] for row in read(PUBLIC / "panel.json")}
    hashes = {}
    for name in ("reader_A.json", "reader_B.json"):
        path = PUBLIC / name
        rows = read(path)
        if (
            len(rows) != len(ids)
            or {r["id"] for r in rows} != ids
            or any(
                not r["note"].strip()
                or any(type(r[k]) is not bool for k in ("grammar", "meaning"))
                for r in rows
            )
        ):
            raise ValueError("Reader has not finished all image judgments")
        hashes[name] = digest(path)
    with (PUBLIC / "frozen.json").open("x") as stream:
        json.dump(hashes, stream, indent=2)
        stream.write("\n")


def score():
    out = PUBLIC / "result.json"
    if out.exists():
        raise FileExistsError(out)
    fit = read(PUBLIC / "fit.json")
    if any(digest(PUBLIC / n) != h for n, h in fit["files"].items()):
        raise ValueError("Fit changed")
    roster = {r["id"] for r in read(PUBLIC / "panel.json")}
    judges = []
    for name, h in read(PUBLIC / "frozen.json").items():
        if digest(PUBLIC / name) != h:
            raise ValueError("Changed assessment")
        rs = read(PUBLIC / name)
        if (
            len(rs) != len(roster)
            or {r["id"] for r in rs} != roster
            or any(
                not r["note"].strip()
                or any(type(r[k]) is not bool for k in ("grammar", "meaning"))
                for r in rs
            )
        ):
            raise ValueError("Invalid review")
        judges.append({r["id"]: r for r in rs})
    if len(judges) != 2:
        raise ValueError("Need both readers")
    counts = {arm: Counter() for arm in ARMS}
    paired = {arm: Counter() for arm in ("parent", "reviewed", "pooled")}
    for r in read(PUBLIC / "emissions.json"):
        ok = {}
        for arm in ARMS:
            id_ = r["arms"][arm]["id"]
            g, m = (all(j[id_][k] for j in judges) for k in ("grammar", "meaning"))
            ok[arm] = g and m
            counts[arm].update(grammar=int(g), meaning=int(m), complete=int(g and m))
        for arm in paired:
            a, b = ok[arm], ok["ordered"]
            paired[arm][
                "both" if a and b else "gain" if b else "loss" if a else "neither"
            ] += 1
    decision = (
        counts["ordered"]["complete"] >= counts["reviewed"]["complete"] + 4
        and counts["ordered"]["complete"] >= counts["pooled"]["complete"] + 2
        and counts["ordered"]["meaning"] >= counts["reviewed"]["meaning"]
    )
    save_json(
        out,
        dict(
            held=32,
            counts=counts,
            paired=paired,
            extend=decision,
            fit=digest(PUBLIC / "fit.json"),
            frozen=digest(PUBLIC / "frozen.json"),
        ),
    )
    print(json.dumps(read(out), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("reserve", "fit", "freeze", "score"))
    action = p.parse_args().action
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    with single_owner(WORK / "lock"):
        {"reserve": reserve, "fit": fit, "freeze": freeze, "score": score}[action]()
