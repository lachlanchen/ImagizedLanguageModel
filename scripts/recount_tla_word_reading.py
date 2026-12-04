"""Recount the sealed word-reading scores by joining original FIT occurrence addresses."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from zipfile import ZipFile

import numpy as np

from scripts import assess_visual_usage as a
from scripts.etym import tla_word_reading_data as data
from scripts.reserve_tla_translation import ROOT, checked
from scripts.reserve_tla_word_reading import OUT
from scripts.score_tla_word_reading import RELEASE, FIELDS, ARMS


def rows(p):
    with gzip.open(p, "rb") as f:
        yield from map(json.loads, f)


def verify(sha):
    freeze = json.loads(checked(RELEASE / "freeze.json", sha))
    result = a.read(OUT / "result.json")
    for root, files in (
        (ROOT, freeze["bindings"]),
        (RELEASE, freeze["files"]),
        (OUT, result["files"]),
    ):
        for p, h in files.items():
            a.require(a.hashfile(root / p) == h, "Altered release constituent")
    a.require(result["freeze_sha256"] == sha, "Score digest differs")
    reserved = a.read(OUT / "reservation.json")
    a.require(
        a.hashfile(data.RECEIPT) in freeze["bindings"].values()
        and a.hashfile(OUT / "reservation.json") in freeze["bindings"].values(),
        "Inner split not bound",
    )
    source_rows = list(rows(OUT / "held.sources.jsonl.gz"))
    fit_ids = {r["id"] for r in rows(OUT / "fit.ids.jsonl.gz")}
    held_ids = {r["id"] for r in source_rows}
    a.require(
        len(fit_ids) == reserved["fit_rows"] and fit_ids.isdisjoint(held_ids),
        "Partition mismatch",
    )
    # The full former-FIT alignment qualification is consulted only after the source-only release.
    corpus = ROOT / "references/evidence/tla_lexical_supervision"
    info = a.read(corpus / "receipt.json")
    path = corpus / "occurrences.jsonl.gz"
    a.require(
        a.hashfile(path) == info["files"][path.name], "Changed editorial alignment"
    )
    gold = {}
    forms = defaultdict(set)
    for x in rows(path):
        if x["id"] in fit_ids:
            forms[x["form"]].add(x["lemma_id"])
        elif x["id"] in held_ids:
            gold[(x["id"], x["word"])] = tuple(x[k] for k in FIELDS)
        else:
            raise ValueError("Unassigned original training row")
    emitted = list(rows(RELEASE / "emissions.jsonl.gz"))
    ledger = iter(rows(OUT / "scores.jsonl.gz"))
    tallies = defaultdict(Counter)
    paired = defaultdict(lambda: defaultdict(list))
    whole = defaultdict(list)
    checked_words = 0
    with ZipFile(RELEASE / "pixels.zip") as z:
        for src, c in zip(source_rows, emitted, strict=True):
            line = data.read(z.read(c["source"] + ".png"))
            a.require(
                src["id"] == c["id"] and src["png_sha256"] == c["source"],
                "Row mismatch",
            )
            for pos, (w, loc) in enumerate(zip(c["words"], src["words"], strict=True)):
                r = next(ledger)
                t = gold[c["id"], loc["word"]]
                a.require(
                    tuple(r["target"][f] for f in FIELDS) == t
                    and r["id"] == loc["id"] == w["id"]
                    and data.read(z.read(w["focal_png"] + ".png"))
                    == (line[loc["word"]],),
                    "Physical/grade disagreement",
                )
                keys = forms[w["form_sha256"]]
                a.require(
                    r["reading_seen"] == (t[0] in keys)
                    and r["stratum"]
                    == (
                        "unseen_form"
                        if not keys
                        else "multiple_fit_ids"
                        if len(keys) > 1
                        else "one_fit_id"
                    ),
                    "Incorrect ambiguity stratum",
                )
                wins = {}
                for arm, v in w["arms"].items():
                    if v is None:
                        continue
                    wins[arm] = []
                    for f, target in zip(FIELDS, t, strict=True):
                        hit = v["predicted"][f] == target
                        tallies[(arm, f)].update(
                            dict(
                                correct=int(hit),
                                eligible=int(bool(target)),
                                answered=int(v["predicted"][f] is not None),
                            )
                        )
                        wins[arm].append(hit)
                    whole[(c["id"], arm)].append(wins[arm])
                if len(keys) > 1 and "exchanged" in wins:
                    for arm in ARMS[1:]:
                        diff = int(wins["context"][0]) - int(wins[arm][0])
                        paired[arm]["source", c["id"]].append(diff)
                        paired[arm]["component", c["component"]].append(diff)
                checked_words += 1
    a.require(
        next(ledger, None) is None and checked_words == len(gold), "Incomplete recount"
    )
    for (arm, f), tally in tallies.items():
        expected = result["strata"]["all"]["fields"][f][arm]
        a.require(all(expected[k] == v for k, v in tally.items()), "Wrong field counts")
        if arm != "exchanged":
            line_hits = sum(
                all(w[FIELDS.index(f)] for w in all_words)
                for (ident, m), all_words in whole.items()
                if m == arm
            )
            a.require(
                line_hits == result["whole"][arm][f]["correct"],
                "Wrong whole-line count",
            )
    for arm, blocks in paired.items():
        for group in ("source", "component"):
            rates = np.array(
                [sum(v) / len(v) for (g, k), v in sorted(blocks.items()) if g == group]
            )
            rng = np.random.Generator(np.random.PCG64(20261210))
            bs = [rng.choice(rates, len(rates)).mean() for _ in range(10000)]
            expected = result["strata"]["shared_ambiguous"]["lemma_comparisons"][arm][
                group
            ]
            a.require(
                np.allclose(
                    np.percentile(bs, [2.5, 97.5]), expected["ci95"], atol=1e-12, rtol=0
                ),
                "Intervals differ",
            )
    receipt = dict(
        freeze_sha256=sha,
        source_rows=len(source_rows),
        original_eligible_words=checked_words,
        inner_fit_rows=len(fit_ids),
        result_sha256=a.hashfile(OUT / "result.json"),
        alignment_sha256=a.hashfile(path),
        code_sha256=a.hashfile(__file__),
    )
    a.save(OUT / "recount.json", a.encode(receipt))
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    verify(parser.parse_args().freeze_sha256)
