"""Exact stopped-surface capacity of an English word canvas under frozen commitments."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.freeze_word_image_translation import (
    MODEL,
    OUT,
    PERMUTED,
    ROOT,
    WHITE,
    read,
)
from scripts.freeze_visual_usage import digest, save
from scripts.write_visual_usage import native

DEST = OUT.parent / "word_image_surface_paths"
PROTOCOL = ROOT / "references/word_image_surface_paths_protocol.md"
ARMS = ("four_step", "one_step", "permuted_ink")
CAP = 192


class Surface:
    """Edges consume all consecutive blanks and one complete pictured word, or EOS."""

    def __init__(self, target, vocabulary, max_gap):
        self.target = tuple(target)
        self.end = len(target)
        self.edges = {}
        for pos in range(self.end + 1):
            start = pos
            while start < self.end and target[start] == WHITE:
                start += 1
            gap = start - pos
            choices = {}
            if gap <= max_gap:
                if start == self.end:
                    choices[0] = self.end
                for end in range(start + 1, self.end + 1):
                    if target[end - 1] == WHITE:
                        break
                    word = vocabulary.get(self.target[start:end])
                    if word is not None:
                        choices[word] = end
            self.edges[pos] = (gap, choices)

    def witness(self, slots, fixed):
        if self.end > CAP:
            return None
        # One prefix per offset suffices: future observations depend only on offset and slot.
        frontier = {0: ()}
        for i in range(slots):
            nxt = {}
            assigned = fixed.get(i)
            for pos, prefix in frontier.items():
                gap, options = self.edges[pos]
                if assigned is None:
                    candidates = options.items()
                else:
                    word, space = assigned
                    if gap != space or word not in options:
                        continue
                    candidates = ((word, options[word]),)
                for word, end in candidates:
                    path = prefix + ((word, gap),)
                    if word == 0:
                        return path
                    if end not in nxt:
                        nxt[end] = path
            if not nxt:
                return None
            frontier = nxt
        return None


def draw_witness(steps, runs):
    cells = []
    for word, gap in steps:
        cells.extend([WHITE] * gap)
        if word == 0:
            return tuple(cells)
        cells.extend(runs[word])
    raise ValueError("A stored witness lacks its terminal event")


def vocabulary_from_release():
    from ilm.visual_lm.usage_writer import OFFSET

    raw = gzip.decompress((MODEL / "ink.bin.gz").read_bytes())
    if len(raw) % 1024:
        raise ValueError("Incomplete ink tile")
    keys = [sha256(raw[i : i + 1024]).hexdigest() for i in range(0, len(raw), 1024)]
    runs = [tuple(keys[j - OFFSET] for j in run) for run in read(MODEL / "runs.json")]
    if runs[0] or len(set(runs)) != len(runs) or any(WHITE in r for r in runs):
        raise ValueError("Invalid EOS or word inventory")
    if any(
        digest(MODEL / name) != digest(PERMUTED / name)
        for name in ("runs.json", "ink.bin.gz")
    ):
        raise ValueError("Output inventories differ")
    return runs, {r: i for i, r in enumerate(runs) if i}


def target_words(target):
    words, run = [], []
    for key in target:
        if key == WHITE:
            if run:
                words.append(tuple(run))
                run = []
        else:
            run.append(key)
    if run:
        words.append(tuple(run))
    return words


def trace_arm(answers, surfaces, static, runs, raw):
    actual = native(raw)[0] if answers["length"] else ()
    slots = answers["predicted_words"] + 1
    fixed = {}
    witnesses = []
    for step in [None, *answers["trace"]]:
        if step is not None:
            for i in step["commits"]:
                if i in fixed:
                    raise ValueError("A slot was committed twice")
                fixed[i] = (step["word_ids"][i], step["gaps"][i])
        paths = [surface.witness(slots, fixed) for surface in surfaces]
        for s, path in zip(surfaces, paths, strict=True):
            if path is not None and draw_witness(path, runs) != s.target:
                raise ValueError("A native decomposition did not reproduce its target")
        witnesses.append(paths)
    if len(fixed) != slots:
        raise ValueError("A frozen final slot is missing")
    per_target = []
    prev = [x is not None for x in static]
    for paths in witnesses:
        exists = [x is not None for x in paths]
        if any(new and not old for old, new in zip(prev, exists, strict=True)):
            raise ValueError("A commitment introduced an impossible surface")
        prev = exists
    for i, s in enumerate(surfaces):
        exact = tuple(actual) == s.target and answers["stop"] == "eos"
        if exact != prev[i]:
            raise ValueError("Final reachability disagrees with frozen PNG and end")
        per_target.append(dict(exact=exact, paths=[paths[i] for paths in witnesses]))
    valid = [any(x is not None for x in p) for p in [static, *witnesses]]
    stages = [
        "inventory_or_limit",
        "predicted_slots",
        *[f"pass_{i+1}" for i in range(len(answers["trace"]))],
    ]
    stage = next(
        (label for label, ok in zip(stages, valid, strict=True) if not ok), "exact"
    )
    return dict(
        stage=stage,
        reachable=valid,
        slots=slots,
        targets=per_target,
        answer_png=answers["png"],
    )


def record(seal):
    from scripts.etym import word_translation_sources as source

    receipt_path = OUT / "freeze.json"
    if digest(receipt_path) != seal:
        raise ValueError("Wrong joint source-only release")
    release = read(receipt_path)
    for n, h in release["bindings"].items():
        if digest(ROOT / n) != h:
            raise ValueError(f"Changed bound asset {n}")
    for n, h in release["files"].items():
        if digest(OUT / n) != h:
            raise ValueError(f"Changed frozen file {n}")
    runs, vocab = vocabulary_from_release()
    arch = read(MODEL / "architecture.json")
    max_slots, max_gap = arch["max_words"] + 1, arch["max_gap"]
    rows = []
    with ZipFile(OUT / "pixels.zip") as archive:
        for c, ref in zip(
            read(OUT / "emissions.json")["cases"],
            source.references(freeze_path=receipt_path, freeze_sha256=seal),
            strict=True,
        ):
            if c["id"] != ref.id or not ref.target_keys:
                raise ValueError("Reference did not match release")
            targets = []
            surfaces = []
            static = []
            for k, h, png in zip(
                ref.target_keys, ref.original_ids, ref.target_pngs, strict=True
            ):
                if tuple(native(png)[0]) != tuple(k):
                    raise ValueError("Reference addressing differs from original image")
                surface = Surface(k, vocab, max_gap)
                path = surface.witness(max_slots, {})
                if path is not None and draw_witness(path, runs) != tuple(k):
                    raise ValueError("Invalid full-inventory path")
                words = target_words(k)
                targets.append(
                    dict(
                        id=h,
                        png=sha256(png).hexdigest(),
                        cells=len(k),
                        canonical_unknown=sum(w not in vocab for w in words),
                        broadest_path=path,
                    )
                )
                surfaces.append(surface)
                static.append(path)
            arms = {}
            for name in ARMS:
                a = c["arms"][name]
                raw = archive.read(a["png"] + ".png")
                if sha256(raw).hexdigest() != a["png"]:
                    raise ValueError("Corrupt original output")
                arms[name] = trace_arm(a, surfaces, static, runs, raw)
            rows.append(dict(id=ref.id, targets=targets, arms=arms))
    if len(rows) != 128:
        raise ValueError("Incorrect external population")
    top = dict(
        sources=len(rows),
        targets=sum(len(r["targets"]) for r in rows),
        vocabulary=len(vocab),
        max_slots=max_slots,
        max_gap=max_gap,
    )
    targets = [t for r in rows for t in r["targets"]]
    top["addressable_surfaces"] = sum(t["broadest_path"] is not None for t in targets)
    top["including_unlisted_canonical_words"] = sum(
        t["broadest_path"] is not None and t["canonical_unknown"] > 0 for t in targets
    )
    for name in ARMS:
        stages = Counter(r["arms"][name]["stage"] for r in rows)
        levels = list(zip(*(r["arms"][name]["reachable"] for r in rows), strict=True))
        top[name] = dict(
            stages=dict(stages),
            sources_remaining=[sum(v) for v in levels],
            first_by_stage={
                s: next(r["id"] for r in rows if r["arms"][name]["stage"] == s)
                for s in stages
            },
        )
    private = ROOT / "artifacts/word_image_surface_paths"
    private.mkdir(parents=True, exist_ok=True)

    def pack(ledger):
        payload = b"".join(
            (json.dumps(r, separators=(",", ":")) + "\n").encode() for r in ledger
        )
        return gzip.compress(payload, mtime=0)

    with TemporaryDirectory(dir=private) as tmp:
        private_path = private / "native_witnesses.jsonl.gz"
        staged = Path(tmp) / private_path.name
        staged.write_bytes(pack(rows))
        staged.replace(private_path)
    # A sequence of native word IDs can reconstruct licensed reference text.
    # Publish addressability and digests; keep the complete witnesses beside the input book.
    for r in rows:
        for t in r["targets"]:
            path = t.pop("broadest_path")
            t["complete_inventory_slots_used"] = None if path is None else len(path)
        for arm in r["arms"].values():
            for t in arm["targets"]:
                t["remaining"] = [p is not None for p in t.pop("paths")]
    with TemporaryDirectory(dir=DEST.parent) as t:
        stage = Path(t) / "export"
        stage.mkdir()
        (stage / "rows.jsonl.gz").write_bytes(pack(rows))
        save(
            stage / "result.json",
            dict(
                summary=top,
                freeze_sha256=seal,
                rows_sha256=digest(stage / "rows.jsonl.gz"),
                native_witnesses_sha256=digest(private_path),
                protocol_sha256=digest(PROTOCOL),
                code_sha256=digest(Path(__file__)),
            ),
        )
        stage.rename(DEST)
    print(json.dumps(top, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    record(parser.parse_args().freeze_sha256)
