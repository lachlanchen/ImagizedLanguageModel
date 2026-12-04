"""Recalculate original Xu wording losses from FIT integers and native saved states."""

import argparse
from collections import Counter, defaultdict
import gzip
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_usage_data as data
from scripts.etym import shuowen_seal_gloss_data as original
from scripts.etym import shuowen_codh_source as codh

NATIVE = data.PUBLIC.with_name("shuowen_context_reading")
OUT = data.PUBLIC.with_name("shuowen_context_loss_recount")
MODES = ("ordered", "bag", "image", "exchanged", "context")
TAIL = 8202
check = codh.check


def keys(png):
    with Image.open(BytesIO(png)) as image:
        check(
            image.mode == "L" and image.height == 32 and image.width % 32 == 0,
            "Malformed strip",
        )
        return [
            codh.digest(image.crop((x, 0, x + 32, 32)).tobytes().translate(data.INVERT))
            for x in range(0, image.width, 32)
        ]


def features(context):
    if not context:
        return
    mask = context.index(None)
    for i, key in enumerate(context):
        if i != mask:
            yield (None, key), (max(-4, min(4, i - mask)), key)


class Counts:
    def __init__(self, ink):
        self.lengths = Counter()
        self.body_vocab = set()
        self.global_counts = defaultdict(Counter)
        self.radical = defaultdict(Counter)
        self.feat = defaultdict(Counter)
        self.fit_words = set()
        self.context_pngs = set()
        by_id = {}
        for r in original.train():
            body = [ink.keys[ch] for ch in r["gloss"][:-1]]
            self.body_vocab.update(body)
            self.fit_words.add(r["gloss"])
            by_id[r["id"]] = body
            self.lengths[len(body)] += 1
            for j, k in enumerate(body):
                self.global_counts[min(j, 3)][k] += 1
                self.radical[r["radical"], min(j, 3)][k] += 1
        for src in data.train():
            ctx = [None if k == data.MASK_KEY else k for k in keys(src["context_png"])]
            self.context_pngs.add(src["context"])
            for pair in features(ctx):
                for feature in pair:
                    for j, k in enumerate(by_id[src["id"]]):
                        self.feat[feature, min(j, 3)][k] += 1
        self.radicals = sorted({r for r, _ in self.radical})
        self.radical_totals = {pair: c.total() for pair, c in self.radical.items()}
        self.feature_totals = {pair: c.total() for pair, c in self.feat.items()}
        check(
            sum(self.lengths.values()) == 5626
            and set(self.global_counts) == set(range(4)),
            "Wrong FIT bank",
        )

    def empirical(self, key, j, rad_probs, context, mode):
        bucket = self.global_counts[j]
        g = bucket[key] / bucket.total()
        if mode == "context":
            base = g
        else:
            base = math.fsum(
                q
                * (self.radical[r, j][key] + 8 * g)
                / (self.radical_totals.get((r, j), 0) + 8)
                for r, q in zip(self.radicals, rad_probs, strict=True)
            )
        if mode == "image" or not context:
            return base
        probs = []
        for bag, ordered in features(context):
            for f in (bag,) if mode == "bag" else (bag, ordered):
                probs.append(
                    (self.feat[f, j][key] + 4 * base)
                    / (self.feature_totals.get((f, j), 0) + 4)
                )
        return math.fsum(probs) / len(probs) if probs else base

    def score(self, body, state):
        n = len(body)
        p_length = (self.lengths[n] + 2.0**-n) / (sum(self.lengths.values()) + 1)
        length = -math.log2(p_length)
        bits = []
        for i, k in enumerate(body):
            p = self.empirical(
                k, min(i, 3), state["q"], state["context_keys"], state["mode"]
            )
            # x86 extended precision represents the universal term directly.
            probability = np.longdouble(p) * (np.longdouble(1023) / 1024) + np.ldexp(
                np.longdouble(1), -TAIL
            )
            bits.append(float(-np.log2(probability)))
        return dict(
            glyph_bits=bits, length_bits=length, bits=math.fsum([length, *bits])
        )


def score_split(split, pin, bank, ink):
    sources = list(data.inputs(split))
    refs = data.references(split, pin)
    emits = original.read_jsonl(NATIVE / (split + ".emissions.jsonl.gz"))
    out = []
    with ZipFile(NATIVE / (split + ".pixels.zip")) as archive:
        for i, (r, s, e) in enumerate(zip(refs, sources, emits, strict=True)):
            d = sources[(i + 1) % len(sources)]
            check(
                r["id"] == s["id"] == e["id"]
                and e["donor_id"] == d["id"]
                and e["donor_context"] == d["context"],
                "Source/donor mismatch",
            )
            target = keys(r["target_png_bytes"])
            body = target[:-1]
            check(
                body == r["body_keys"] and target[-1] == ink.keys["也"],
                "Target readback differs",
            )
            row = dict(
                id=s["id"],
                group=s["group"],
                split=split,
                ordinal=i,
                target_png=r["target_png"],
                fit_context=s["context"] in bank.context_pngs,
                states={},
                target_cells=len(body),
            )
            row["tail_positions"] = [
                j for j, k in enumerate(body) if k not in bank.global_counts[min(j, 3)]
            ]
            row["unseen_positions"] = [
                j for j, k in enumerate(body) if k not in bank.body_vocab
            ]
            row["unseen_keys"] = sorted({body[j] for j in row["unseen_positions"]})
            q = e["arms"]["ordered"]["state"]["q"]
            check(
                len(q) == len(bank.radicals)
                and abs(math.fsum(q) - 1) < 1e-10
                and min(q) >= 0,
                "Invalid optical posterior",
            )
            for mode in MODES:
                a = e["arms"][mode]
                state = a["state"]
                used = d if mode == "exchanged" else s
                ctx = (
                    []
                    if mode == "image"
                    else [
                        None if k == data.MASK_KEY else k
                        for k in keys(used["context_png"])
                    ]
                )
                check(
                    state["context_keys"] == ctx
                    and state["q"] == (None if mode == "context" else q)
                    and state["mode"] == mode,
                    "Frozen conditioning differs",
                )
                scores = bank.score(body, state)
                check(
                    [j for j, x in enumerate(scores["glyph_bits"]) if x == TAIL]
                    == row["tail_positions"],
                    "Wrong universal destinations",
                )
                from_archive = keys(archive.read(a["png"] + ".png"))
                check(
                    from_archive[:-1] == a["body_keys"]
                    and from_archive[-1] == target[-1]
                    and [ink.keys[c] for c in a["gloss"]] == from_archive,
                    "Free opening readback differs",
                )
                row["states"][mode] = scores | dict(
                    physical=from_archive == target,
                    literal=r["gloss"] == a["gloss"],
                    png=a["png"],
                    free_unseen=a["gloss"] not in bank.fit_words,
                )
            out.append(row)
    return out


def summarize(rows):
    n = len(rows)
    cells = sum(r["target_cells"] for r in rows)
    tails = sum(len(r["tail_positions"]) for r in rows)
    result = dict(
        families=n,
        body_cells=cells,
        universal_only_cells=tails,
        universal_only_bits=tails * TAIL,
        outside_body_vocab=sum(len(r["unseen_positions"]) for r in rows),
        distinct_outside_body_vocab=len(set().union(*(r["unseen_keys"] for r in rows))),
        families_with_tail=sum(bool(r["tail_positions"]) for r in rows),
        fit_contexts=sum(r["fit_context"] for r in rows),
        by_position=[
            dict(
                position=j + 1,
                cells=sum(r["target_cells"] > j for r in rows),
                tail=sum(j in r["tail_positions"] for r in rows),
                never_in_body=sum(j in r["unseen_positions"] for r in rows),
            )
            for j in range(4)
        ],
        laws={},
        ordered_vs={},
    )
    for m in MODES:
        bits = math.fsum(r["states"][m]["bits"] for r in rows)
        result["laws"][m] = dict(
            total_bits=bits,
            bits_per_family=bits / n,
            bits_per_cell=bits / cells,
            length_and_empirical_bits=bits - TAIL * tails,
            physical=sum(r["states"][m]["physical"] for r in rows),
            literal=sum(r["states"][m]["literal"] for r in rows),
            free_unseen=sum(r["states"][m]["free_unseen"] for r in rows),
        )
        if m != "ordered":
            delta = np.array(
                [
                    r["states"][m]["bits"] - r["states"]["ordered"]["bits"]
                    for r in sorted(rows, key=lambda r: r["group"])
                ]
            )
            indices = np.random.default_rng(20261222).integers(n, size=(10000, n))
            result["ordered_vs"][m] = dict(
                mean_bits_saved=float(delta.mean()),
                interval=np.quantile(
                    delta[indices].mean(axis=1), [0.025, 0.975]
                ).tolist(),
                changed_pngs=sum(
                    r["states"][m]["png"] != r["states"]["ordered"]["png"] for r in rows
                ),
            )
    return result


def main(pin):
    started = perf_counter()
    data.verify_native(pin)
    seal = json.loads((NATIVE / "freeze.json").read_bytes())
    ink = Ink.load(
        expected_sha256="dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae"
    )
    bank = Counts(ink)
    check(
        bank.radicals == seal["radicals"] and np.ldexp(np.longdouble(1), -TAIL) > 0,
        "Unsupported arithmetic or changed radicals",
    )
    groups = {}
    rows = []
    for s in ("dev", "test"):
        block = score_split(s, pin, bank, ink)
        groups[s] = summarize(block)
        rows.extend(block)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        d = Path(tmp) / OUT.name
        d.mkdir()
        file = d / "rows.jsonl.gz"
        file.write_bytes(
            gzip.compress(b"".join(codh.dump(r) + b"\n" for r in rows), mtime=0)
        )
        cg = Path("/sys/fs/cgroup") / Path(
            "/proc/self/cgroup"
        ).read_text().strip().split("::")[-1].lstrip("/")
        result = dict(
            native_sha256=pin,
            prep_sha256=data.PREPARATION_SHA,
            rows_sha256=codh.file_hash(file),
            source=codh.file_hash(Path(__file__)),
            fit_lengths=dict(bank.lengths),
            split=groups,
            independent_reference_replay_sha256=codh.file_hash(
                data.PUBLIC / "reference_replay.json"
            ),
            cpu=sorted(os.sched_getaffinity(0)),
            seconds=perf_counter() - started,
            cgroup={
                k: (cg / k).read_text().strip()
                for k in (
                    "memory.max",
                    "memory.swap.max",
                    "memory.peak",
                    "memory.swap.peak",
                )
            },
        )
        (d / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        d.rename(OUT)
    print(codh.file_hash(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze-sha256", required=True)
    main(p.parse_args().freeze_sha256)
