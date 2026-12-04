"""Freeze masked inscription predictions on both cohorts before attaching their answers."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from ilm.visual_lm.oracle_radical_counts import RadicalCounts, dictionary_radicals
from scripts.etym import obimd_gap_data as data
from scripts.freeze_visual_usage import digest, save
from scripts.freeze_word_image_translation import Packet

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/obimd_sign_pair"
PANEL = ROOT / "references/evidence/obimd_sign_pair_assessment"
MODEL = ROOT / "models/obimd_pair_writer"
WORK = ROOT / "artifacts/obimd_sign_pair_emission"
DICT = ROOT / "datasets/ilm_etym/zh/shuowen.jsonl.gz"
MODES = ("learned", "optical_count", "position_frequency")
PREFIXES = {"dev": "", "test": "test_"}


def bindings(fit_hash, preparation, dev, test):
    pins = {}

    def pin(path, expected=None):
        value = digest(path)
        if expected is not None and value != expected:
            raise ValueError(f"Checksum mismatch for {path}")
        pins[str(path.relative_to(ROOT))] = value

    pin(MODEL / "fit.json", fit_hash)
    fit = data.read_json(MODEL / "fit.json")
    required = {
        "writer.safetensors",
        "labels.json",
        "exemplars.bin.gz",
        "counts.json.gz",
        "training.jsonl.gz",
    }
    if not required.issubset(fit["files"]):
        raise ValueError("Incomplete fitted model")
    for name, expected in fit["pins"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unexpected fit binding path")
        pin(ROOT / path, expected)
    for name, expected in fit["files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected checkpoint member")
        pin(MODEL / name, expected)
    pin(data.RECEIPT, preparation)
    info = data.receipt()
    for name, expected in info["files"].items():
        if (data.PUBLIC / name).is_file():
            pin(data.PUBLIC / name, expected)
    for split, value in (("dev", dev), ("test", test)):
        path = PANEL / (PREFIXES[split] + "reservation.json")
        pin(path, value)
        if data.read_json(path)["preparation_sha256"] != preparation:
            raise ValueError("Reservation belongs to a different corpus")
    for path in (
        Path(__file__).resolve(),
        Path(data.__file__),
        DICT,
        ROOT / "ilm/visual_lm/obimd_pair_writer.py",
        ROOT / "ilm/visual_lm/oracle_radical_counts.py",
        ROOT / "scripts/write_obimd_pair.py",
        ROOT / "scripts/freeze_word_image_translation.py",
        ROOT / "scripts/freeze_visual_usage.py",
        ROOT / "references/oracle_inscription_release_protocol.md",
        ROOT / "references/obimd_pair_writer_protocol.md",
        ROOT / "references/obimd_sign_pair_assessment_protocol.md",
    ):
        pin(path)
    return pins


def check_answer(answer, bank, mask, mode):
    pair = tuple(answer["labels"])
    if len(pair) != 2 or answer["mask"] != mask or answer["mode"] != mode:
        raise ValueError("Incorrect output address")
    with Image.open(BytesIO(answer["png"])) as im:
        if im.format != "PNG" or im.mode != "L" or im.size != (128, 64):
            raise ValueError("Invalid pair image format")
        pixels = np.asarray(im)
    for i, label in enumerate(pair):
        expected = np.unpackbits(np.frombuffer(bank[label], np.uint8)).reshape(64, 64)
        if not np.array_equal(pixels[:, 64 * i : 64 * (i + 1)], (1 - expected) * 255):
            raise ValueError("Emitted sign differs from its training exemplar")
    ranks = answer["top_pairs"]
    pairs = [tuple(r["labels"]) for r in ranks]
    if (
        len(ranks) != min(5, len(bank) ** 2)
        or len(set(pairs)) != len(pairs)
        or pairs[0] != pair
    ):
        raise ValueError("Inconsistent joint rankings")
    if any(len(p) != 2 or any(x not in bank for x in p) for p in pairs):
        raise ValueError("Unaddressed joint rank")
    if len(answer["topk"]) != 2 or len(answer["topk_logp"]) != 2:
        raise ValueError("Missing marginal ranks")
    logs = [[r["logp"] for r in ranks]]
    for labels, scores in zip(answer["topk"], answer["topk_logp"], strict=True):
        if (
            len(labels) != min(5, len(bank))
            or len(scores) != len(labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("Wrong marginal ranking length")
        if any(x not in bank for x in labels):
            raise ValueError("Unaddressed marginal rank")
        logs.append(scores)
    for v in logs:
        if not np.all(np.isfinite(v)) or max(v) > 1e-5 or np.any(np.diff(v) > 1e-5):
            raise ValueError("Invalid ranked log probabilities")


def release_case(src, row, model, graph, packet):
    cells, k = data.decode(src.png)
    visible = model.read_visible(src.png, k)
    if len(visible) != len(cells) or any(
        (x is None) != (y is None) for x, y in zip(cells, visible)
    ):
        raise ValueError("Optical recognition changed the visible positions")
    if any(x is not None and x not in model.label_exemplars for x in visible):
        raise ValueError("Unaddressed visible estimate")
    c = dict(
        id=src.id,
        piece=src.piece,
        group=src.group,
        component=src.component,
        length=len(cells),
        mask=k,
        source=packet.image(src.png),
        donor_id=row["donor_id"],
    )
    if any(c[key] != row[key] for key in c) or k != src.mask_start:
        raise ValueError("Masked input disagrees with reservation")
    arms, seconds = {}, {}
    for mode in MODES:
        start = perf_counter()
        answer = model.predict(src.png, k, mode=mode)
        seconds[mode] = perf_counter() - start
        check_answer(answer, model.label_exemplars, k, mode)
        arms[mode] = dict(answer, png=packet.image(answer["png"]))
    left, right = visible[k - 1], visible[k + 2]
    predictions = {}
    for name in graph.maps:
        q = graph.predict(left, right, name)
        raw = data.reply([model.label_exemplars[a] for a in q["labels"]])
        predictions[name] = dict(q, png=packet.image(raw))
    return dict(
        c,
        arms=arms,
        seconds=seconds,
        graph=dict(id=src.id, visible=visible, arms=predictions),
    )


def exchange(cases):
    buckets = defaultdict(list)
    for row in cases:
        buckets[row["length"], row["mask"]].append(row)
    for group in buckets.values():
        for i, row in enumerate(group):
            donor = next(
                (
                    group[(i + d) % len(group)]
                    for d in range(1, len(group))
                    if group[(i + d) % len(group)]["piece"] != row["piece"]
                ),
                None,
            )
            if row["donor_id"] != (donor["id"] if donor else None):
                raise ValueError(
                    "Exchange donor disagrees with registered cyclic order"
                )
            row["arms"]["exchanged"] = donor["arms"]["learned"] if donor else None


def validate(pins):
    seal = data.read_json(PUBLIC / "freeze.json")
    required = {"catalog.json", "radical_counts.json.gz", "graph_fit.json"}
    required.update(
        p + f
        for p in PREFIXES.values()
        for f in ("emissions.json", "pixels.zip", "graph.json")
    )
    if seal["bindings"] != pins or set(seal["files"]) != required:
        raise ValueError("Incorrect or incomplete emission release")
    if any(digest(PUBLIC / f) != h for f, h in seal["files"].items()):
        raise ValueError("Release digest mismatch")
    return digest(PUBLIC / "freeze.json")


@torch.inference_mode()
def freeze(fit_hash, prep_hash, dev_hash, test_hash):
    from ilm.visual_lm.obimd_pair_writer import PairWriter

    pins = bindings(fit_hash, prep_hash, dev_hash, test_hash)
    if PUBLIC.exists():
        return validate(pins)
    start = perf_counter()
    model = PairWriter.load(MODEL)
    bank = data.exemplars()
    if model.label_exemplars != bank:
        raise ValueError("Model's exemplar bank differs from TRAIN")
    graph = RadicalCounts.fit(data.train_sequences(), bank, dictionary_radicals(DICT))
    fingerprint = sha256(data.compact(sorted(pins.items()))).hexdigest()
    with closing(
        sqlite3.connect(WORK / (fingerprint + ".sqlite"))
    ) as db, TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS images(cohort TEXT, sha TEXT, raw BLOB, PRIMARY KEY(cohort,sha));
            CREATE TABLE IF NOT EXISTS rows(cohort TEXT, id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(cohort,id));
        """)
        stage = Path(tmp) / "release"
        stage.mkdir()
        graph.save(stage / "radical_counts.json.gz")
        graph = RadicalCounts.load(stage / "radical_counts.json.gz")
        authentic, permuted = graph.maps["authentic"], graph.maps["permuted"]
        save(
            stage / "graph_fit.json",
            dict(
                pairs=len(graph.pairs),
                occurrences=sum(graph.base_counts),
                visible_sign_occurrences=sum(graph.frequencies.values()),
                covered_labels=len(authentic),
                covered_occurrences=sum(graph.frequencies[a] for a in authentic),
                distinct_radicals=len(set(authentic.values())),
                changed_assignments=sum(authentic[x] != permuted[x] for x in authentic),
            ),
        )
        catalog = {
            a: sha256(data.pixels([b])).hexdigest() for a, b in sorted(bank.items())
        }
        save(stage / "catalog.json", catalog)
        for split, prefix in PREFIXES.items():
            packet = Packet(db, split)
            with db:
                for a, b in bank.items():
                    if packet.image(data.pixels([b])) != catalog[a]:
                        raise ValueError("Exemplar PNG checksum mismatch")
            reservation = data.read_json(PANEL / (prefix + "reservation.json"))["cases"]
            rows, graph_rows = [], []
            for src, r in zip(data.inputs(split), reservation, strict=True):
                if src.id != r["id"] or sha256(src.png).hexdigest() != r["source"]:
                    raise ValueError("Source order or PNG changed")
                item = packet.once(
                    src.id, r, lambda: release_case(src, r, model, graph, packet)
                )
                graph_rows.append(item.pop("graph"))
                rows.append(item)
                if len(rows) % 100 == 0:
                    print(f"{split} {len(rows)}/{len(reservation)}", flush=True)
            exchange(rows)
            packet.finish(stage, prefix, rows)
            save(stage / (prefix + "graph.json"), {"cases": graph_rows})
            print(f"{split}: {len(rows)} frozen", flush=True)
        files = {p.name: digest(p) for p in sorted(stage.iterdir())}
        save(
            stage / "freeze.json",
            dict(
                bindings=pins,
                files=files,
                thread_count=1,
                seconds=perf_counter() - start,
            ),
        )
        stage.rename(PUBLIC)
    return validate(pins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "preparation", "dev", "test"):
        parser.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            "Verified joint freeze",
            freeze(
                args.fit_sha256,
                args.preparation_sha256,
                args.dev_sha256,
                args.test_sha256,
            ),
        )
