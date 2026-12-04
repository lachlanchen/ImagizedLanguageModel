"""Recount definition accuracy, vote restoration and paired intervals from original bytes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import (
    OUT,
    SPLITS,
    file_sha,
    read_rows,
)
from scripts.review_tla_translation import canon, zip_bytes
from scripts.score_visual_derivative import ARMS, METHODS


def recount(native_pin, qwen_pin, primary_pin, secondary_pin):
    require(
        file_sha(data.NATIVE / "freeze.json") == native_pin
        and file_sha(data.QWEN / "freeze.json") == qwen_pin,
        "Wrong output seals",
    )
    result = read(OUT / "result.json")
    for name, digest in result["files"].items():
        require(file_sha(OUT / name) == digest, "Changed joined evidence")
    ledger = {r["id"]: r for r in read_rows(OUT / "scores.jsonl.gz")}
    votes = read_rows(OUT / "judgments.jsonl.gz")
    outcomes = {(v["id"], v["arm"], v["reviewer"]): v["stopped_whole"] for v in votes}
    require(len(outcomes) == len(votes) == 576, "Unexpected joined card addresses")
    exact = {}
    examples = {}
    for split in SPLITS:
        original = data.NATIVE / (split + ".pixels.zip")
        refs = list(data.references(split, native_pin, qwen_pin))
        native = read_rows(data.NATIVE / (split + ".emissions.jsonl.gz"))
        exact[split] = Counter()
        with ZipFile(original) as images:
            for ref, row in zip(refs, native, strict=True):
                addressed = ledger[ref["id"]]
                require(
                    ref["id"] == row["id"]
                    and ref["definitions"] == addressed["references"],
                    "Reference attachment mismatch",
                )
                for a in ARMS:
                    v = row["arms"][a]
                    text = ink.read_answer(images.read(v["png"] + ".png"))
                    hit = (
                        bool(text) and v["stop"] == "eos" and text in ref["definitions"]
                    )
                    require(
                        hit == addressed["arms"][a]["stopped_exact"],
                        "Original PNG recount differs",
                    )
                    exact[split][a] += hit
            selected = defaultdict(list)
            firsts = result["reviewers"]["primary"]["splits"][split]["first"]
            for role, sid in firsts.items():
                if sid is not None:
                    selected[sid].append(role)
            for sid, roles in selected.items():
                entry = ledger[sid]
                with ZipFile(data.QWEN / "pixels.zip") as qimgs:
                    pieces = {"source.png": images.read(entry["source"] + ".png")}
                    for a in METHODS:
                        source = qimgs if a == "qwen" else images
                        pieces[a + ".png"] = source.read(
                            entry["arms"][a]["png"] + ".png"
                        )
                pieces["addresses.json"] = encode(
                    dict(
                        row=entry,
                        roles=roles,
                        judgments=[v for v in votes if v["id"] == sid],
                        source_credit="Princeton WordNet 3.0; English Wiktionary contributors via Kaikki.",
                    )
                )
                path = OUT / "specimens" / split / (sid + ".zip")
                save(path, zip_bytes(pieces))
                examples[str(path.relative_to(OUT))] = file_sha(path)
    for role, pin in (("primary", primary_pin), ("secondary", secondary_pin)):
        folder = OUT / "reading" / role
        require(file_sha(folder / "ballot.json") == pin, "Wrong original ballot")
        ballot = read(folder / "ballot.json")
        packet = read(folder / "packet.json")
        observed = {
            (c["source_png"], c["answer"]): v
            for c, v in zip(packet["cards"], ballot["votes"], strict=True)
            if c["id"] == v["id"]
        }
        require(len(observed) == len(packet["cards"]), "Unexpected card collision")
        for split in SPLITS:
            panel = sorted(
                (
                    r
                    for r in ledger.values()
                    if r["split"] == split and "qwen" in r["arms"]
                ),
                key=lambda r: r["group"].encode(),
            )
            for comp in ("edit", "nearest", "exchanged", "base", "qwen"):
                delta = []
                for r in panel:
                    bits = []
                    for a in ("masked", comp):
                        v = r["arms"][a]
                        grade = observed[r["source"], canon(v["text"])]
                        whole = (
                            bool(v["text"].strip())
                            and grade["fidelity"] == "whole"
                            and v["stop"] == "eos"
                        )
                        require(
                            whole == outcomes[r["id"], a, role],
                            "Reconstructed meaning differs",
                        )
                        bits.append(int(whole))
                    delta.append(bits[0] - bits[1])
                stats = result["reviewers"][role]["splits"][split]["paired"][comp]
                require(
                    len(delta) == 24
                    and stats["gain"] == delta.count(1)
                    and stats["loss"] == delta.count(-1),
                    "Discordant pair recount differs",
                )
                sample = np.random.default_rng(20261205).integers(
                    0, 24, size=(10000, 24)
                )
                simulated = [sum(delta[i] for i in draw) / 24 for draw in sample]
                require(
                    np.allclose(
                        np.quantile(simulated, [0.025, 0.975]),
                        stats["interval"],
                        atol=1e-15,
                    ),
                    "Bootstrap recount differs",
                )
    receipt = dict(
        result_sha256=file_sha(OUT / "result.json"),
        native=native_pin,
        qwen=qwen_pin,
        primary=primary_pin,
        secondary=secondary_pin,
        graded_rows=len(ledger),
        native_outputs=len(ledger) * 5,
        joined_votes=len(outcomes),
        native_stopped_exact=exact,
        specimens=examples,
        script=file_sha(Path(__file__)),
    )
    save(OUT / "recount.json", encode(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "qwen", "primary", "secondary"):
        p.add_argument(key)
    a = p.parse_args()
    recount(a.native, a.qwen, a.primary, a.secondary)
