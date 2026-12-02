"""Train optical selection from assessed alternatives and write from held pictured sentences."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest

from ilm.visual_lm.discourse_actions import WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from ilm.visual_lm.reviewed_span_choice import Choice, Fluency, ReviewedWriter
from ilm.visual_lm.span_image_writer import MODEL, SpanImageWriter
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.evaluate_visual_clause_split import Readback
from scripts.find_authored_split_pairs import DISCO
from scripts.fit_visual_spans import Images, MANIFEST
from scripts.natural_reason_data import runs
from scripts.review_span_choices import (
    EARLIER,
    PROTOCOL,
    PUBLIC,
    corpus,
    read,
    read_reviews,
    review_id,
)
from scripts.train_discourse_twins import DATA, ROOT, digest, save_json, single_owner

WORK = ROOT / "artifacts/reviewed_span_choice"
WEIGHTS = ROOT / "models/reviewed_span_choice/chooser.json.gz"


def training():
    old = read(EARLIER / "preparation.json")
    older = {
        r["family"]: {k: v["id"] for k, v in r["choices"].items()}
        for r in old["selected"]
    }
    old_reviews = []
    for name, h in read(EARLIER / "frozen_reviews.json").items():
        if digest(EARLIER / name) != h:
            raise ValueError("Previous training reviews changed")
        old_reviews.append({r["id"]: r for r in read(EARLIER / name)})
    recent = {r["family"]: r["choices"] for r in read(PUBLIC / "training_choices.json")}
    fresh = read_reviews("training")

    def axes(family, arm):
        ids, reviews = (older, old_reviews) if family in older else (recent, fresh)
        grades = [rev[ids[family][arm]] for rev in reviews]
        return [sum(g[k] for g in grades) / 2 for k in ("grammar", "meaning")]

    rows, palette = corpus()
    if list(older) != [r["family"] for r in rows[:24]] or list(recent) != [
        r["family"] for r in rows[24:72]
    ]:
        raise ValueError("Training order changed")
    index = WordImages(DATA)

    def ids(words):
        return tuple(index.read_word(b"".join(palette[i] for i in w)) for w in words)

    samples = []
    paired_sources = set()
    for i, r in enumerate(rows):
        src = ids(r["source"])
        paired_sources.add(src)
        if i < 72:
            for arm in ("automatic", "revision"):
                samples.append((src, [ids(g) for g in r[arm]], axes(r["family"], arm)))
    return index, samples, paired_sources


def rosters(excluded):
    fluency = []
    all_fit = set()
    held = {}
    with (DATA / "train.jsonl").open("rb") as stream:
        for i, raw in enumerate(stream):
            r = json.loads(raw)
            if i != r["id"]:
                raise ValueError("Training release order changed")
            src = tuple(r["src"])
            if i < 32768:
                all_fit.add(src)
                if src not in excluded:
                    fluency.append(src)
            elif i < 33024:
                all_fit.update((src, tuple(r["twin_src"])))
            elif src not in excluded and src not in all_fit:
                held[i] = src
                all_fit.add(src)
                if len(held) == 32:
                    break
    if len(held) != 32 or set(fluency) & set(held.values()):
        raise ValueError("Fresh panel overlaps training")
    return fluency, held


def spellings(held):
    result = {}
    with gzip.open(DATA / "train.locators.jsonl.gz", "rt") as rows, ZipFile(
        DISCO
    ) as archive, archive.open("discofuse_v1/wikipedia/train.tsv") as stream:
        for row in rows:
            family, _, offset, size, h, *_ = json.loads(row)
            if family not in held:
                continue
            from hashlib import sha256

            stream.seek(offset)
            raw = stream.read(size)
            if sha256(raw).hexdigest() != h:
                raise ValueError("Source release row changed")
            result[family] = raw.split(b"\t", 1)[0].decode()
            if len(result) == len(held):
                break
    return result


def fit():
    dest = PUBLIC / "fit.json"
    if dest.exists():
        raise FileExistsError(dest)
    start = monotonic()
    if digest(DATA / "manifest.json") != MANIFEST:
        raise ValueError("Changed million-family corpus")
    for name, h in read(DATA / "manifest.json")["files"].items():
        if (
            name
            in {
                "glyphs.npy",
                "words.jsonl",
                "train.locators.jsonl.gz",
                "features.npy",
                "bank_ids.npy",
                "edits.json",
            }
            and digest(DATA / name) != h
        ):
            raise ValueError("Changed optical training bank")
    index, samples, paired = training()
    sources, held = rosters(paired)
    training_start = monotonic()
    lm = Fluency.fit(sources)
    model = Choice.fit(lm, samples)
    fit_seconds = monotonic() - training_start
    parent = SpanImageWriter(MODEL)
    text = spellings(held)
    reader = Readback([dict(text=v) for v in text.values()])
    decisions, panel = [], {}
    with TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        weights = stage / "chooser.json.gz"
        model.save(weights, parent.literals, index.word_ink)
        restored = ReviewedWriter(weights)
        with ZipFile(stage / "answers.zip", "w") as archive:
            images = Images(archive)
            for family, src in held.items():
                words = [index.word_ink(w) for w in src]
                if runs(text[family]) != words:
                    raise ValueError("Held source readback failed")
                page = picture(words)
                source_image = images.add(page)
                if sum(read_runs(page), []) != words:
                    raise ValueError("Page layout changed source words")
                options, chosen, probs = model.choose(parent.grammar, src)
                row = dict(
                    family=family,
                    source=source_image,
                    candidates=[
                        dict(rule=i, grammar=float(p[0]), meaning=float(p[1]))
                        for (i, _), p in zip(options, probs, strict=True)
                    ],
                    selected=chosen,
                    arms={},
                )
                for arm, pos in (("parent", 0), ("reviewed", chosen)):
                    rule, groups = options[pos]
                    ans, deployed = (parent if arm == "parent" else restored).answer(
                        page
                    )
                    tgt = [[index.word_ink(w) for w in g] for g in groups]
                    if rule != deployed or not np.array_equal(
                        np.asarray(ans), np.asarray(render_answer(tgt))
                    ):
                        raise ValueError("Standalone free-writing replay failed")
                    h = images.add(ans)
                    if read_answer(archive.read(h + ".png")) != tgt:
                        raise ValueError("Emitted words or boundaries changed")
                    blind = review_id(family, h)
                    row["arms"][arm] = dict(id=blind, answer=h, rule=rule)
                    panel[blind] = dict(
                        id=blind,
                        source=text[family],
                        answer=reader.decode(tgt, text[family]),
                    )
                decisions.append(row)
        elapsed = monotonic() - start
        rss = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if rss >= 4 * 2**30 or elapsed > 600:
            raise RuntimeError("Training resource budget exceeded")
        save_json(
            stage / "held_panel.json", sorted(panel.values(), key=lambda q: q["id"])
        )
        save_json(stage / "held_emissions.json", decisions)
        info = dict(
            source=MANIFEST,
            parent={
                name: digest(MODEL / name) for name in ("grammar.json", "literals.zip")
            },
            protocol=digest(PROTOCOL),
            axes=["grammar", "meaning"],
            labelled_families=72,
            observations=len(samples),
            source_pages=len(sources),
            unigrams=len(lm.words),
            bigrams=len(lm.edges),
            seconds=elapsed,
            fit_seconds=fit_seconds,
            peak_rss=rss,
            held=len(held),
            masked=len(panel),
            changed=sum(r["selected"] != 0 for r in decisions),
            candidate_count=dict(Counter(len(r["candidates"]) for r in decisions)),
            weights=digest(weights),
            files={
                n: digest(stage / n)
                for n in ("held_panel.json", "held_emissions.json", "answers.zip")
            },
            training_reviews=digest(PUBLIC / "training_frozen.json"),
        )
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        if WEIGHTS.exists() and digest(WEIGHTS) != info["weights"]:
            raise ValueError("Conflicting previous weights")
        weights.replace(WEIGHTS)
        for n in info["files"]:
            (stage / n).replace(PUBLIC / n)
        save_json(dest, info)
        print(json.dumps(info, indent=2))


def score():
    dst = PUBLIC / "result.json"
    if dst.exists():
        raise FileExistsError(dst)
    receipt = read(PUBLIC / "fit.json")
    if (
        any(digest(PUBLIC / n) != h for n, h in receipt["files"].items())
        or digest(WEIGHTS) != receipt["weights"]
    ):
        raise ValueError("Frozen trial changed")
    readers = read_reviews("held")
    outcomes = {k: Counter() for k in ("parent", "reviewed")}
    pairs = Counter()
    for row in read(PUBLIC / "held_emissions.json"):
        complete = {}
        for arm, c in row["arms"].items():
            grades = [r[c["id"]] for r in readers]
            g, m = (all(v[k] for v in grades) for k in ("grammar", "meaning"))
            outcomes[arm].update(grammar=int(g), meaning=int(m), complete=int(g and m))
            complete[arm] = g and m
        old, new = complete["parent"], complete["reviewed"]
        pairs[
            "both" if new and old else "gain" if new else "loss" if old else "neither"
        ] += 1
    g, l = pairs["gain"], pairs["loss"]
    save_json(
        dst,
        dict(
            families=32,
            changed=receipt["changed"],
            outcomes=outcomes,
            paired=pairs,
            two_sided_sign_p=binomtest(g, g + l).pvalue if g + l else 1.0,
            extend=g - l >= 4
            and outcomes["reviewed"]["meaning"] >= outcomes["parent"]["meaning"],
            frozen=digest(PUBLIC / "held_frozen.json"),
            fit=digest(PUBLIC / "fit.json"),
        ),
    )
    print(json.dumps(read(dst), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score"))
    opts = p.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    WORK.mkdir(parents=True, exist_ok=True)
    with single_owner(WORK / "lock"):
        (fit if opts.action == "fit" else score)()
