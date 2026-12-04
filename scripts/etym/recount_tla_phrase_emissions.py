"""Recount every native answer from published source and training word-image addresses."""

import argparse
from collections import Counter
import json
from zipfile import ZipFile

from scripts.etym import tla_translation_data as native
from scripts.etym import tla_phrase_translation_data as data
from scripts.freeze_tla_phrase_relay import NATIVE
from scripts.write_tla_glossary import immutable


def recount(pin):
    seal = NATIVE / "freeze.json"
    assert native.file_hash(seal) == pin
    release = json.loads(seal.read_bytes())
    for base, files in ((NATIVE, release["files"]), (data.ROOT, release["bindings"])):
        for f, h in files.items():
            assert native.file_hash(base / f) == h, f
    fit = {r.id: r for r in data.train()}
    fits = {r.target for r in fit.values()}
    readings = native.readings()
    palette = native.train_palette()
    result = {}
    for split in data.SPLITS:
        prefix = "" if split == "dev" else "test_"
        rows = json.loads((NATIVE / (prefix + "emissions.json")).read_bytes())["cases"]
        counts = Counter()
        with ZipFile(NATIVE / (prefix + "pixels.zip")) as z:
            for i, (r, src) in enumerate(zip(rows, data.inputs(split), strict=True)):
                assert (src.id, src.component, src.png) == (
                    r["id"],
                    r["component"],
                    z.read(r["source"] + ".png"),
                )
                donor = next(
                    o
                    for j in range(1, len(rows))
                    if (o := rows[(i + j) % len(rows)])["component"] != r["component"]
                )
                assert (
                    r["donor_id"] == donor["id"]
                    and r["arms"]["exchanged"] == donor["arms"]["context"]
                )
                assert set(r["arms"]) == {"context", "ink", "nearest", "exchanged"}
                counts["source_lines"] += 1
                for mode, a in r["arms"].items():
                    raw = z.read(a["png"] + ".png")
                    seq = native.read(raw)
                    reading = " ".join(
                        "".join(readings[cell][0] for cell in word) for word in seq
                    )
                    assert (
                        native.H(raw) == a["png"] and native.pack(seq, palette) == raw
                    )
                    assert reading == a["text"]
                    assert a["stop"] == ("eos" if seq else "empty") and a[
                        "length"
                    ] == max(0, len(seq) - 1 + sum(map(len, seq)))
                    assert a["verbatim_train"] == (seq in fits)
                    counts["rendered_output_instances"] += 1
                    if mode == "exchanged":
                        counts["donor_replays"] += 1
                        continue
                    trace = a["trace"]
                    if a["status"] in ("nearest", "fallback_nearest"):
                        assert fit[trace["training_id"]].target == seq
                        counts["complete_training_templates"] += 1
                        continue
                    emitted = []
                    cursor = 0
                    for edge in trace["segments"]:
                        f = edge["witness"]
                        witness = fit[f["id"]]
                        j, k = f["target"]
                        a0, a1 = f["source"]
                        assert 0 <= j <= k <= len(
                            witness.target
                        ) and 0 <= a0 < a1 <= sum(map(bool, witness.source))
                        assert (
                            edge["start"] == cursor
                            and edge["end"] - cursor == a1 - a0
                            and witness.component == f["component"]
                        )
                        words = witness.target[j:k]
                        assert seq[
                            edge["out_start"] : edge["out_end"]
                        ] == words and edge["out_start"] == len(emitted)
                        emitted.extend(words)
                        cursor = edge["end"]
                        counts["word_edges"] += 1
                        counts["silent_edges"] += not words
                    assert tuple(emitted) == seq and cursor == sum(
                        map(bool, src.source)
                    )
                    counts["complete_phrase_paths"] += 1
        result[split] = counts
    receipt = data.PUBLIC / "emission_recount.json"
    immutable(
        receipt,
        (
            json.dumps(
                dict(
                    native_sha256=pin,
                    code_sha256=native.file_hash(__file__),
                    splits=result,
                ),
                indent=2,
            )
            + "\n"
        ).encode(),
    )
    print(native.file_hash(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-sha256", required=True)
    recount(p.parse_args().native_sha256)
