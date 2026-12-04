"""Fit both registered native phrase tables on the original Egyptian–German FIT links."""

import argparse
from collections import defaultdict
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import numpy as np

from ilm.tla_phrase_writer import (
    MODES,
    ROOT,
    PhraseWriter,
    Reader,
    encoded,
    file_sha,
    source_words,
)
from scripts.train_tla_contextual_reader import resources

DEST = ROOT / "models/tla_phrase_writer"
PREP_SHA = "10c1f8ad74ec8c10029d66bec8c6c35358dde12caf49b104393d732a9eac1a4d"
ROSTER_SHA = "8f616e411fbb09edf5c31847367fde725c77fab685e5f427c559493378f37a63"
PREREG_SHA = "cbdbb401b2e2de1ab00a1dde685bb43d71378b5f335d2f2f165a1f77f167b8fc"


def align(sources, targets, vocabulary_size):
    pairs, src_pos, tgt_pos, diagonals = [], [], [], []
    source_offset = target_offset = 0
    for source, target in zip(sources, targets, strict=True):
        n, m = len(source), len(target)
        i, j = np.indices((n, m))
        pairs.append((np.asarray(source)[:, None] * vocabulary_size + target).ravel())
        src_pos.append((source_offset + i).ravel())
        tgt_pos.append((target_offset + j).ravel())
        source_offset += n
        target_offset += m
        diagonals.append(np.exp(-3 * abs((i + 0.5) / n - (j + 0.5) / m)).ravel())
    support, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    diagonal = np.concatenate(diagonals)

    def directed(position, conditioning):
        positions = np.concatenate(position)
        table = np.ones(len(support))
        for _ in range(4):
            weight = diagonal * table[inverse]
            denominator = np.bincount(positions, weights=weight)
            mass = np.bincount(inverse, weights=weight / denominator[positions])
            table = mass / np.bincount(conditioning, weights=mass)[conditioning]
        return table[inverse]

    scores = (
        diagonal
        * directed(tgt_pos, support // vocabulary_size)
        * directed(src_pos, support % vocabulary_size)
    )
    anchors = []
    offset = 0
    for source, target in zip(sources, targets, strict=True):
        size = len(source) * len(target)
        block = scores[offset : offset + size].reshape(len(source), len(target))
        anchors.append(block.argmax(axis=0).tolist())
        offset += size
    return anchors, dict(
        position_pairs=len(inverse),
        cooccurring_types=len(support),
        sweeps_per_direction=4,
    )


def intervals(n, target, anchors, empty_id):
    """Yield unique (source interval, target interval) occurrences in one line."""
    linked = [[] for _ in range(n)]
    for j, i in enumerate(anchors):
        linked[i].append(j)
    for start in range(n):
        positions = []
        for end in range(start + 1, min(n, start + 3) + 1):
            positions.extend(linked[end - 1])
            consistent = None
            if positions:
                lo, hi = min(positions), max(positions) + 1
                if (
                    hi - lo <= 6
                    and hi - lo == len(positions)
                    and any(t != empty_id for t in target[lo:hi])
                ):
                    consistent = (lo, hi)
                    yield start, end, lo, hi, "consistent"
            if end != start + 1:
                continue
            if not positions:
                boundary = next(
                    (j for j, anchor in enumerate(anchors) if anchor > start),
                    len(target),
                )
                yield start, end, boundary, boundary, "deletion"
            for j in positions:
                if target[j] != empty_id and (j, j + 1) != consistent:
                    yield start, end, j, j + 1, "lexical"


def fit_arm(streams, targets, vocabulary_size, empty_id):
    vocab = {}
    sources = [
        tuple(vocab.setdefault(key, len(vocab)) for key in line) for line in streams
    ]
    anchors, stats = align(sources, targets, vocabulary_size)
    counts = defaultdict(dict)
    deletion_count = 0
    for row, (source, target, links) in enumerate(
        zip(sources, targets, anchors, strict=True)
    ):
        for start, end, lo, hi, kind in intervals(len(source), target, links, empty_id):
            surface = target[lo:hi]
            options = counts[source[start:end]]
            if surface not in options:
                options[surface] = [0, [row, start, end, lo, hi, kind]]
            options[surface][0] += 1
            deletion_count += kind == "deletion"
    table = []
    for key, options in counts.items():
        selected = sorted(options.items(), key=lambda item: (-item[1][0], item[0]))[:8]
        table.append(
            [
                key,
                sum(value[0] for value in options.values()),
                [[target, count, address] for target, (count, address) in selected],
            ]
        )
    stats.update(
        words=sum(map(len, sources)),
        types=len(vocab),
        phrase_keys=len(table),
        phrase_occurrences=sum(total for _, total, _ in table),
        null_occurrences=deletion_count,
        retained_edges=sum(len(opts) for _, _, opts in table),
        retained_null_edges=sum(
            not surface for _, _, opts in table for surface, _, _ in opts
        ),
    )
    return dict(vocabulary=list(vocab), table=table, anchors=anchors), stats


def project(lines, palette, reader, render, probes):
    vocab = {}
    rows, targets, context, ink = [], [], [], []
    for line in lines:
        png = render(line.source, palette)
        projected = source_words(png, reader)
        forms = [record["form_sha256"] for record in projected]
        if not forms or not any(line.target):
            raise ValueError("Empty bilingual FIT line")
        if len(probes) < 16:
            probes.append((line.id, png))
        rows.append([line.id, line.component, forms])
        targets.append(
            tuple(vocab.setdefault(tuple(w), len(vocab)) for w in line.target)
        )
        context.append(tuple(w["key"] for w in projected))
        ink.append(tuple("i:" + form for form in forms))
    return (
        dict(rows=rows, targets=targets, target_words=list(vocab)),
        dict(context=context, ink=ink),
        vocab.get(()),
    )


def save(path, payload):
    with path.open("wb") as stream, gzip.GzipFile(
        filename="", fileobj=stream, mode="wb", compresslevel=5, mtime=0
    ) as output:
        output.write(encoded(payload))


def bindings(prep_sha, roster_sha):
    from scripts.etym import tla_phrase_translation_data as data

    if (prep_sha, roster_sha) != (PREP_SHA, ROSTER_SHA):
        raise ValueError("External registration mismatch")
    pins = {}

    def pin(path, expected=None):
        absolute = ROOT / path
        actual = file_sha(absolute)
        if expected is not None and actual != expected:
            raise ValueError(f"Digest mismatch: {path}")
        pins[str(absolute.relative_to(ROOT))] = actual

    pin(data.RECEIPT, prep_sha)
    pin("references/evidence/tla_phrase_assessment/reservation.json", roster_sha)
    pin(
        "references/tla_phrase_assessment_protocol.md",
        "ffd61c267476c3e24a56da38469bdd539cd68f8e860782d2f93944dbc0f26c9e",
    )
    pin("references/tla_phrase_writer_protocol.md", PREREG_SHA)
    prep = json.loads(data.RECEIPT.read_bytes())
    pin(Path(data.__file__), prep["api_sha256"])
    pin(data.PROTOCOL, prep["protocol_sha256"])
    prefix = data.native.PUBLIC
    pin(
        prefix / "preparation.json",
        "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109",
    )
    original = json.loads((prefix / "preparation.json").read_bytes())
    for name in ("train.jsonl.gz", "train.ink.gz"):
        pin(prefix / name, original["files"][name])
    pin(Path(data.native.__file__), original["api_sha256"])
    for name, expected in (
        (
            "tla_contextual_reader",
            "7e435e4be1ff6fb000996fbe4e3bcdd15ff540f5ed1e95d86afc6d71127bc1fb",
        ),
        (
            "tla_analogical_writer",
            "0a0bafd1587dc2076e6ee7980bb81c35f3c97009ea920fed9284b518fa2d76c6",
        ),
    ):
        folder = ROOT / "models" / name
        pin(folder / "fit.json", expected)
        for filename, digest in json.loads((folder / "fit.json").read_bytes())[
            "files"
        ].items():
            pin(folder / filename, digest)
    for filename in (
        "ilm/tla_contextual_reader.py",
        "ilm/tla_phrase_writer.py",
        "ilm/visual_lm/tla_analogical_writer.py",
        "scripts/train_tla_phrases.py",
        "scripts/train_tla_contextual_reader.py",
        "scripts/write_tla_phrases.py",
    ):
        pin(filename)
    return pins


def replay(stage, scratch, probes, receipt):
    source = scratch / "first.png"
    source.write_bytes(probes[0][1])
    for mode in MODES:
        start = monotonic()
        runtime = PhraseWriter.load(stage, modes=(mode,))
        loaded = monotonic()
        expected = None
        for _, png in probes:
            item = runtime.predict(png, mode)
            if expected is None:
                expected = item
        end = monotonic()
        cli_start = monotonic()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_tla_phrases",
                "--model",
                str(stage),
                "--source",
                str(source),
                "--mode",
                mode,
                "--output",
                str(scratch / "out.png"),
                "--trace",
                str(scratch / "out.json"),
            ],
            cwd=ROOT,
            check=True,
        )
        cli_end = monotonic()
        if (scratch / "out.png").read_bytes() != expected.pop("png") or json.loads(
            (scratch / "out.json").read_bytes()
        ) != json.loads(encoded(expected)):
            raise ValueError("Fresh-process FIT PNG or trace mismatch")
        receipt["fit_replay"][mode] = dict(
            load_seconds=loaded - start,
            calls=len(probes),
            predict_seconds=end - loaded,
            cli_wall_seconds=cli_end - cli_start,
            first_png_sha256=file_sha(scratch / "out.png"),
            first_trace_sha256=file_sha(scratch / "out.json"),
        )
        del runtime


def production(prep_sha, roster_sha):
    from scripts.etym import tla_phrase_translation_data as data

    cg = resources()
    start, cpu = monotonic(), process_time()
    pins = bindings(prep_sha, roster_sha)
    probes = []
    reader = Reader.load(ROOT / "models/tla_contextual_reader")
    shared, streams, empty_id = project(
        data.train(), data.train_palette(), reader, data.native.pack, probes
    )
    del reader
    rows = shared["rows"]
    if (
        len(rows) != 12712
        or len({r[0] for r in rows}) != 12712
        or len({r[1] for r in rows}) != 87
    ):
        raise ValueError("FIT exposure mismatch")
    receipt = dict(
        bindings=pins,
        files={},
        rows=len(rows),
        components=87,
        source_projection_seconds=monotonic() - start,
        source_words=sum(map(len, streams["ink"])),
        target_slots=sum(map(len, shared["targets"])),
        target_types=len(shared["target_words"]),
        arms={},
        fit_replay={},
        probe_ids=[x[0] for x in probes],
    )
    with TemporaryDirectory(dir=DEST.parent, prefix=".tla-phrase-") as tmp:
        scratch = Path(tmp)
        stage = scratch / "model"
        stage.mkdir()
        save(stage / "shared.json.gz", shared)
        for mode in ("context", "ink"):
            t = monotonic()
            arm, stats = fit_arm(
                streams[mode], shared["targets"], receipt["target_types"], empty_id
            )
            save(stage / (mode + ".json.gz"), arm)
            del arm
            receipt["arms"][mode] = dict(stats, fit_and_save_seconds=monotonic() - t)
        for path in sorted(stage.iterdir()):
            receipt["files"][path.name] = file_sha(path)
        del shared, streams
        (stage / "fit.json").write_bytes(encoded(receipt))
        replay(stage, scratch, probes, receipt)
        receipt.update(
            elapsed_seconds=monotonic() - start,
            process_cpu_seconds=process_time() - cpu,
            affinity=sorted(os.sched_getaffinity(0)),
            cgroup={
                k: (cg / k).read_text().strip()
                for k in (
                    "memory.max",
                    "memory.peak",
                    "memory.swap.max",
                    "memory.swap.peak",
                    "cpu.max",
                    "cpu.stat",
                )
            },
        )
        (stage / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if DEST.exists():
            raise FileExistsError(DEST)
        stage.rename(DEST)
    print("terminal", file_sha(DEST / "fit.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    work = ROOT / "artifacts/tla_phrase_writer"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if DEST.exists():
            raise FileExistsError(DEST)
        production(args.source_sha256, args.reservation_sha256)
