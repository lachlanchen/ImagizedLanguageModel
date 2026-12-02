"""Enumerate and assess the actual free sentence repertoire on the first twelve held sources."""

import argparse
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.reviewed_span_choice import ReviewedWriter, candidates
from scripts.evaluate_visual_boundary_origins import read_answer
from scripts.evaluate_visual_clause_split import Readback
from scripts.fit_reviewed_span_choice import PUBLIC, WEIGHTS, WORK
from scripts.fit_visual_spans import Images
from scripts.review_span_choices import read, read_reviews, review_id
from scripts.train_discourse_twins import ROOT, digest, save_json, single_owner

PLAN = ROOT / "references/reviewed_span_repertoire_protocol.md"


def emit():
    receipt = PUBLIC / "repertoire.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    start = monotonic()
    checkpoint = read(PUBLIC / "fit.json")
    if digest(WEIGHTS) != checkpoint["weights"] or any(
        digest(PUBLIC / n) != h for n, h in checkpoint["files"].items()
    ):
        raise ValueError("Primary evidence changed")
    writer = ReviewedWriter(WEIGHTS)
    held = read(PUBLIC / "held_emissions.json")[:12]
    readings = {r["id"]: r for r in read(PUBLIC / "held_panel.json")}
    sources = [dict(text=readings[r["arms"]["parent"]["id"]]["source"]) for r in held]
    decode = Readback(sources)
    panel, mapping = [], []
    with TemporaryDirectory(dir=WORK) as td, ZipFile(PUBLIC / "answers.zip") as primary:
        stage = Path(td)
        with ZipFile(stage / "repertoire.zip", "w") as archive:
            imgs = Images(archive)
            for h, src in zip(held, sources, strict=True):
                with Image.open(BytesIO(primary.read(h["source"] + ".png"))) as page:
                    ids, ink = writer.encode_page(page)
                alts = list(candidates(writer.parent.grammar, ids))
                if [i for i, _ in alts] != [c["rule"] for c in h["candidates"]]:
                    raise ValueError("Rule repertoire changed")
                choices = []
                for rule, groups in alts:
                    pixels = [[ink[w] for w in g] for g in groups]
                    ans = imgs.add(render_answer(pixels))
                    if read_answer(archive.read(ans + ".png")) != pixels:
                        raise ValueError("Unfaithful pixel readback")
                    blind = review_id(h["family"], "full-set|" + ans)
                    if any(c["id"] == blind for c in choices):
                        raise ValueError("Duplicate candidate pixels")
                    choices.append(dict(rule=rule, id=blind, image=ans))
                    panel.append(
                        dict(
                            id=blind,
                            source=src["text"],
                            answer=decode.decode(pixels, src["text"]),
                        )
                    )
                if (
                    choices[0]["image"] != h["arms"]["parent"]["answer"]
                    or choices[h["selected"]]["image"]
                    != h["arms"]["reviewed"]["answer"]
                ):
                    raise ValueError(
                        "Primary answers disagree with complete generation"
                    )
                mapping.append(
                    dict(
                        family=h["family"],
                        source=h["source"],
                        choices=choices,
                        chosen=h["selected"],
                    )
                )
        save_json(stage / "repertoire_panel.json", sorted(panel, key=lambda r: r["id"]))
        save_json(stage / "repertoire_map.json", mapping)
        elapsed = monotonic() - start
        if elapsed > 120:
            raise TimeoutError("Panel generation exceeded two minutes")
        names = ("repertoire.zip", "repertoire_panel.json", "repertoire_map.json")
        hashes = {n: digest(stage / n) for n in names}
        for name in names:
            (stage / name).replace(PUBLIC / name)
        save_json(
            receipt,
            dict(
                primary=digest(PUBLIC / "fit.json"),
                protocol=digest(PLAN),
                files=hashes,
                families=len(held),
                candidates=len(panel),
                seconds=elapsed,
            ),
        )
        print(len(panel), "candidate images on", len(held), "sources")


def score():
    out = PUBLIC / "repertoire_result.json"
    if out.exists():
        raise FileExistsError(out)
    prep = read(PUBLIC / "repertoire.json")
    if any(digest(PUBLIC / name) != h for name, h in prep["files"].items()):
        raise ValueError("Archived repertoire changed")
    reviews = read_reviews("repertoire")
    cases = []
    totals = Counter()
    for row in read(PUBLIC / "repertoire_map.json"):
        good = [
            all(rev[c["id"]]["grammar"] and rev[c["id"]]["meaning"] for rev in reviews)
            for c in row["choices"]
        ]
        best = any(good)
        initial, chosen = good[0], good[row["chosen"]]
        totals.update(
            ceiling=int(best),
            parent=int(initial),
            reviewed=int(chosen),
            selection_loss=int(best and not chosen),
            repertoire_loss=int(not best),
            accepted_candidates=sum(good),
        )
        cases.append(
            dict(family=row["family"], good=good, parent=initial, chosen=chosen)
        )
    save_json(
        out,
        dict(
            families=12,
            totals=totals,
            cases=cases,
            extend_selection=totals["ceiling"] >= 8 and totals["selection_loss"] >= 3,
            frozen=digest(PUBLIC / "repertoire_frozen.json"),
            repertoire=digest(PUBLIC / "repertoire.json"),
        ),
    )
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("emit", "score"))
    action = parser.parse_args().action
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    with single_owner(WORK / "lock"):
        (emit if action == "emit" else score)()
