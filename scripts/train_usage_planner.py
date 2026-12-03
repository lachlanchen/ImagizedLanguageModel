"""Fit the registered word-and-frame writer once on the authenticated TRAIN release."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import joblib

from ilm.visual_lm import usage_planner as core
from scripts.etym import audit_kaikki_translation_cues as cue
from scripts.etym import prepare_kaikki_chinese_senses as data


ROOT = data.ROOT
MODEL = ROOT / "models/visual_usage_planner"
PROTOCOL = ROOT / "references/visual_usage_planner_protocol.md"
RESERVE = ROOT / "references/evidence/visual_usage_planner_assessment/reservation.json"
PROJECTION = ROOT / "references/evidence/kaikki_word_plan_inputs/sources.json"
ORIGINAL = ROOT / "references/evidence/visual_usage_writer/freeze.json"
QUALITY_SHA = "4558794523c18cf2e89df8a3d592b2f7485224df215f5c980154a0ad5fce0002"
PREP_SHA = cue.PREP_SHA
FREEZE_SHA = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
INPUT_SHA = "406ac804a9e927656fbeb46ae249b10b60f1dfe153478f21617d00e34cda3c0a"
RESERVE_SHA = "a01fde3b1af166f07444c3457c5cc614342d5cdc633626dfbf9a814f493d3b65"
digest = data.native.hashfile


def bindings():
    actual = {
        data.RECEIPT: PREP_SHA,
        cue.PUBLIC / "quality.json": QUALITY_SHA,
        RESERVE: RESERVE_SHA,
        ORIGINAL: FREEZE_SHA,
        PROJECTION: INPUT_SHA,
        PROTOCOL: "a02b736d13e7cc62a009d7a23362bb58112f147c28632ff8da93b30cfb76fddd",
        ROOT
        / "references/visual_usage_planner_assessment_protocol.md": "a623f416995d65592a7da411d28534d1b4ca41c1550963812bd2b8660f2025b2",
    }
    quality = json.loads((cue.PUBLIC / "quality.json").read_bytes())
    census = json.loads((cue.PUBLIC / "census.json").read_bytes())
    if not quality["qualifies"] or (
        quality["passed_heads"],
        quality["eligible_heads"],
    ) != (21, 177):
        raise ValueError("Qualification failed")
    actual[cue.PUBLIC / "census.json"] = quality["census_sha256"]
    for name in ("pairs.jsonl.gz", "addresses.jsonl.gz"):
        actual[cue.PUBLIC / name] = census["files"][name]
    prep = json.loads(data.RECEIPT.read_bytes())
    for name in ("train.jsonl.gz", "characters.json", "tiles.bin.gz"):
        actual[data.PUBLIC / name] = prep["files"][name]
    actual[cue.REG] = cue.REG_SHA
    actual[Path(cue.__file__)] = census["source_code_sha256"]
    for p in (
        Path(__file__),
        Path(core.__file__),
        Path(data.__file__),
    ):
        actual[p] = digest(p)
    for p, h in actual.items():
        if digest(p) != h:
            raise ValueError(f"Changed bound input {p}")
    return {str(p.relative_to(ROOT)): h for p, h in actual.items()}


def training_targets(rows, raw, addresses, paired):
    pos = {r["id"]: i for i, r in enumerate(rows)}
    if len(pos) != len(rows):
        raise ValueError("Repeated training row")
    alphabet = defaultdict(set)
    for r, n in zip(rows, raw, strict=True):
        if r["id"] != n["id"]:
            raise ValueError("Training row order mismatch")
        for field in ("gloss", "translation"):
            for k, ch in zip(r[field] or (), n[field] or "", strict=True):
                if ch.isalpha():
                    alphabet[k].add(ch)
    general = {}
    for k, chars in alphabet.items():
        letters = {c.lower() for c in chars if c.isascii()}
        general[k] = next(iter(letters)) if len(letters) == 1 else None
    stop = cue.stops()

    @lru_cache(maxsize=None)
    def occurrences(seq):
        return sorted(
            span for spans in cue.spans(seq, general, stop).values() for span in spans
        )

    by_id = {r["id"]: r["spans"] for r in addresses}
    votes = defaultdict(Counter)
    directions = []
    for pair in paired:
        left, right = pair["rows"]
        for own, foil, witnesses in zip(
            (left, right), (right, left), pair["witnesses"], strict=True
        ):
            i, j = pos[own], pos[foil]
            if (
                rows[i]["head"] != rows[j]["head"]
                or rows[i]["gloss"] == rows[j]["gloss"]
            ):
                raise ValueError("Invalid same-head contrast")
            start, end = min(
                tuple(s) for w in witnesses for s in by_id[own][w]["gloss"]
            )
            word = rows[i]["gloss"][start:end]
            votes[i][word] += 1
            directions.append((i, j, word))
    spans, weights = [], []
    sources = Counter()
    for i, r in enumerate(rows):
        gloss = r["gloss"]
        choices = occurrences(gloss)
        if i in votes:
            choices = [s for s in choices if gloss[s[0] : s[1]] in votes[i]]
            span = max(choices, key=lambda s: votes[i][gloss[s[0] : s[1]]])
            origin, w = "qualified_pair", 4
        elif choices:
            t = r["translation"] or ()
            targets = {t[a:b] for a, b in occurrences(t)}
            shared = [s for s in choices if gloss[s[0] : s[1]] in targets]
            span = (shared or choices)[0]
            origin, w = ("shared_translation", 2) if shared else ("gloss_only", 1)
        else:
            span, origin, w = None, "retrieval_only", 0
        sources[origin] += 1
        spans.append(span)
        weights.append(w)
    degree = Counter(i for i, _, _ in directions)
    return (
        spans,
        weights,
        [(i, j, w, degree[i]) for i, j, w in directions],
        dict(sources),
    )


def fit(stage, pins):
    start, cpu = monotonic(), process_time()
    rows = list(data.train())
    if len(rows) != 36808:
        raise ValueError("Incomplete TRAIN")
    spans, weights, pairs, kinds = training_targets(
        rows,
        data.native.read_rows(data.PUBLIC / "train.jsonl.gz"),
        data.native.read_rows(cue.PUBLIC / "addresses.jsonl.gz"),
        data.native.read_rows(cue.PUBLIC / "pairs.jsonl.gz"),
    )
    if len(pairs) != 4180 or kinds["qualified_pair"] != 968:
        raise ValueError("Qualified supervision differs")
    model = core.Planner.fit(rows, spans, weights, pairs, data.palette())
    receipt = dict(
        rows=len(rows),
        pictured_heads=len({r["head"] for r in rows}),
        label_sources=kinds,
        qualified_directions=len(pairs),
        anchor_surfaces=len(model.anchors),
        frames=len(model.frames),
        complete_train_glosses=len(model.glosses),
        output_tiles=len(model.ink),
        seen_source_features=model.source.shape[0],
        train_id_sha256=sha256("\n".join(r["id"] for r in rows).encode()).hexdigest(),
    )
    checkpoint = stage / "planner.joblib"
    sample = rows[0]
    expected = model.predict(sample["head"], sample["example"])
    joblib.dump(model, checkpoint, compress=3, protocol=5)
    del model
    if (
        core.Planner.load(checkpoint).predict(sample["head"], sample["example"])
        != expected
    ):
        raise ValueError("Restored plan differs")
    receipt.update(
        bindings=pins,
        checkpoint_sha256=digest(checkpoint),
        checkpoint_bytes=checkpoint.stat().st_size,
        affinity=sorted(os.sched_getaffinity(0)),
        address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],
        elapsed_seconds=monotonic() - start,
        cpu_seconds=process_time() - cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (stage / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def limits():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    limits()
    work = ROOT / "artifacts/visual_usage_planner"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "production.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = bindings()
        if not (MODEL / "fit.json").exists():
            with TemporaryDirectory(dir=MODEL.parent) as tmp:
                stage = Path(tmp) / "release"
                stage.mkdir()
                fit(stage, pins)
                stage.rename(MODEL)
        r = json.loads((MODEL / "fit.json").read_bytes())
        if (
            pins != r["bindings"]
            or digest(MODEL / "planner.joblib") != r["checkpoint_sha256"]
        ):
            raise ValueError("Existing checkpoint differs")
        print("Fit verified", digest(MODEL / "fit.json"), flush=True)


if __name__ == "__main__":
    main()
