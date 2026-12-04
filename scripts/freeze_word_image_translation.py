"""Freeze Chinese-only translations and the separate pictured definition readout."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from ilm.visual_lm.ordered_block_translation import BlockTranslator
from ilm.visual_lm.translation_writer import Translator
from scripts.freeze_ordered_translation import EVIDENCE, ROOT, read, validate_answer
from scripts.freeze_visual_usage import Archive, digest, save
from scripts.write_visual_usage import native

MODEL = ROOT / "models/visual_word_run_translation"
PERMUTED = ROOT / "models/visual_word_run_translation_permuted"
OUT = EVIDENCE / "visual_word_translation"
WORK = ROOT / "artifacts/visual_word_translation"
SOURCE = EVIDENCE / "word_translation_sources"
PANEL = EVIDENCE / "visual_word_translation_assessment/reservation.json"
OLD = EVIDENCE / "visual_ordered_translation/freeze.json"
OLD_SHA = "75230bec1c0bbb0db331bdebd6f2089a4755e48118b7cd400d6807443d3e1528"
CONTROL_MODEL = ROOT / "models/visual_translation_writer/genuine"
BLOCK_MODEL = ROOT / "models/visual_block_translation"
WHITE = sha256(bytes(1024)).hexdigest()


def json_data(value):
    if isinstance(value, dict):
        return {k: json_data(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_data(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_data(value.tolist())
    if isinstance(value, np.generic):
        return json_data(value.item())
    return value


def bindings(fit_sha, permuted_sha, source_sha, panel_sha):
    pins = {}

    def pin(path, expected=None):
        h = digest(path)
        if expected is not None and h != expected:
            raise ValueError(f"Binding changed: {path}")
        pins[path.relative_to(ROOT).as_posix()] = h

    for directory, expect_sha in ((MODEL, fit_sha), (PERMUTED, permuted_sha)):
        pin(directory / "fit.json", expect_sha)
        files = read(directory / "fit.json")["files"]
        if not {
            "writer.safetensors",
            "runs.json",
            "ink.bin.gz",
            "output.json",
            "architecture.json",
        } <= set(files):
            raise ValueError("Incomplete release of fitted model")
        for name, h in files.items():
            if Path(name).name != name:
                raise ValueError("Unsafe model receipt path")
            pin(directory / name, h)
    pin(MODEL / "comparison.json")
    pin(SOURCE / "preparation.json", source_sha)
    for name in (
        "sources.jsonl",
        "sources.zip",
        "source_credits.jsonl",
        "kaikki_dev.json",
    ):
        pin(SOURCE / name)
    pin(PANEL, panel_sha)
    pin(OLD, OLD_SHA)
    for name, h in read(OLD)["bindings"].items():
        pin(ROOT / name, h)
    for name in ("emissions.json", "pixels.zip"):
        # The old Kaikki manifest provides only head/query/option images here.
        pin(EVIDENCE / "visual_usage_writer" / name)
    for path in (
        Path(__file__).resolve(),
        ROOT / "scripts/etym/word_translation_sources.py",
        ROOT / "ilm/visual_lm/word_run_translation.py",
        ROOT / "scripts/write_visual_word_run_translation.py",
        ROOT / "references/visual_word_run_translation_protocol.md",
        ROOT / "references/visual_word_translation_assessment_protocol.md",
        ROOT / "references/word_image_translation_release_protocol.md",
    ):
        pin(path)
    return pins


class Packet:
    """Durable native images and rows, each committed only after one complete input."""

    def __init__(self, db, cohort):
        self.db = db
        self.cohort = cohort

    def image(self, raw):
        h = sha256(raw).hexdigest()
        self.db.execute(
            "INSERT OR IGNORE INTO images VALUES(?,?,?)", (self.cohort, h, raw)
        )
        return h

    def once(self, key, original, make):
        fingerprint = sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        row = self.db.execute(
            "SELECT fingerprint,payload FROM rows WHERE cohort=? AND id=?",
            (self.cohort, key),
        ).fetchone()
        if row:
            if row[0] != fingerprint:
                raise ValueError("Source changed across resume")
            return json.loads(row[1])
        with self.db:
            result = make()
            payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
            self.db.execute(
                "INSERT INTO rows VALUES(?,?,?,?)",
                (self.cohort, key, fingerprint, payload),
            )
        return result

    def finish(self, target, prefix, cases):
        if len({c["id"] for c in cases}) != len(cases):
            raise ValueError("Repeated source ID")
        save(target / (prefix + "emissions.json"), {"cases": cases})
        with ZipFile(target / (prefix + "pixels.zip"), "w") as z:
            archive = Archive(z)
            for h, raw in self.db.execute(
                "SELECT sha,raw FROM images WHERE cohort=? ORDER BY sha", (self.cohort,)
            ):
                if archive.put(raw) != h:
                    raise ValueError("Corrupt cached PNG")


def verify_word_answer(answer, runs):
    n = answer["predicted_words"] + 1
    passes = answer["passes"]
    active = [True] * n
    previous = None
    if n < 1 or passes not in (1, 4) or len(answer["trace"]) != passes:
        raise ValueError("Invalid word canvas dimensions")
    for step, stage in enumerate(answer["trace"], 1):
        words, gaps, confidence = (stage[k] for k in ("word_ids", "gaps", "confidence"))
        if (
            stage["pass"] != step
            or stage["active"] != active
            or any(len(x) != n for x in (words, gaps, confidence))
        ):
            raise ValueError("Invalid refinement trace")
        if any(w < 0 or w >= len(runs) for w in words) or any(g < 0 for g in gaps):
            raise ValueError("Invalid word or space address")
        if not all(math.isfinite(v) for v in confidence):
            raise ValueError("Nonfinite confidence")
        if previous:
            for i in range(n):
                if not active[i] and any(
                    stage[k][i] != previous[k][i]
                    for k in ("word_ids", "gaps", "confidence")
                ):
                    raise ValueError("A committed position changed")
        ranked = sorted(
            (i for i, on in enumerate(active) if on), key=lambda i: (-confidence[i], i)
        )
        left = (passes - step) * n // passes
        commits = ranked[: len(ranked) - left]
        if stage["commits"] != commits:
            raise ValueError("Different confidence ordering or commit count")
        for i in commits:
            active[i] = False
        previous = stage
    if any(active) or any(answer[k] != previous[k] for k in ("word_ids", "gaps")):
        raise ValueError("Unfinished or inconsistent final canvas")
    cells = []
    stop = "no_eos"
    for word, gap in zip(answer["word_ids"], answer["gaps"], strict=True):
        cells.extend([WHITE] * gap)
        cells.extend(runs[word])
        if len(cells) > 192:
            cells = cells[:192]
            stop = "cap"
            break
        if word == 0:
            stop = "eos"
            break
    seen = native(answer["png"])[0] if answer["length"] else ()
    if (
        tuple(cells) != tuple(seen)
        or len(cells) != answer["length"]
        or stop != answer["stop"]
    ):
        raise ValueError("Original pixels or stop differ from run addresses")


def encode_answer(packet, answer):
    meta = dict(answer)
    image = meta.pop("png")
    stop, length = meta["stop"], meta["length"]
    if stop not in {"eos", "cap", "no_eos"}:
        raise ValueError("Unknown termination")
    validate_answer(image, "eos" if stop == "no_eos" else stop, length)
    return dict(json_data(meta), png=packet.image(image))


def score(runtime, state, target):
    r = json_data(runtime.score_conditioned(state, target))
    eligible = r["fully_addressed"] and r["within_cap"] and r["length_supported"]
    if (
        not math.isfinite(r["score"])
        or not math.isfinite(r["log_score"])
        or r["events"] < 1
    ):
        raise ValueError("Invalid collapsed score")
    r["strict_score"] = r["score"] if eligible else None
    return r


def fresh_row(src, packet, runtime, permuted, block, previous):
    arms = {}
    seconds = {}

    def emit(name, call):
        start = perf_counter()
        result = call()
        seconds[name] = perf_counter() - start
        if name in {"one_step", "four_step"}:
            verify_word_answer(result, runtime.runs)
        if name == "permuted_ink":
            verify_word_answer(result, permuted.runs)
        arms[name] = encode_answer(packet, result)

    def ordered():
        out = block.generate(src.png)
        return {k: out[k] for k in ("png", "stop", "length")}

    def glyph():
        raw, stop, length = previous.free(previous.condition(src.png))
        return dict(png=raw, stop=stop, length=length)

    emit("one_step", lambda: runtime.generate(src.png, passes=1))
    emit("four_step", lambda: runtime.generate(src.png, passes=4))
    emit("permuted_ink", lambda: permuted.generate(src.png, passes=4))
    emit("ordered", ordered)
    emit("genuine_free", glyph)
    for k in ("word_ids", "gaps", "confidence"):
        if arms["one_step"]["trace"][0][k] != arms["four_step"]["trace"][0][k]:
            raise ValueError("First pass predictions differed between the two runs")
    if arms["one_step"]["predicted_words"] != arms["four_step"]["predicted_words"]:
        raise ValueError("Pass count changed initial length")
    return dict(
        id=src.id,
        domain=src.domain,
        component=src.component,
        source=packet.image(src.png),
        arms=arms,
        seconds=seconds,
    )


def bind_exchange(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"]].append(row)
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("Same-domain exchange needs two sources")
        for i, row in enumerate(group):
            donor = group[(i + 1) % len(group)]
            row["arms"]["exchanged"] = dict(
                donor["arms"]["four_step"], donor_id=donor["id"]
            )


def sense_row(item, packet, runtime, permuted, lookup):
    def native_image(h):
        raw = lookup(h)
        if packet.image(raw) != h:
            raise ValueError("Kaikki source PNG failed checksum")
        return raw

    head_raw = native_image(item["head"])
    head = runtime.condition(head_raw)
    control_head = permuted.condition(head_raw)
    if len(item["candidates"]) != 2 or len(item["examples"]) != 2:
        raise ValueError("Expected paired Kaikki inputs")
    options = [native_image(c["png"]) for c in item["candidates"]]
    examples = []
    for e in item["examples"]:
        query = native_image(e["png"])
        state = runtime.condition(query)
        control_state = permuted.condition(query)
        control = permuted.generate_conditioned(control_state, passes=4)
        verify_word_answer(control, permuted.runs)
        four_raw = runtime.generate_conditioned(state, passes=4)
        one_raw = runtime.generate_conditioned(state, passes=1)
        for answer in (four_raw, one_raw):
            verify_word_answer(answer, runtime.runs)
        free, one = encode_answer(packet, four_raw), encode_answer(packet, one_raw)
        examples.append(
            dict(
                e,
                free=free,
                one_step=one,
                permuted_ink=encode_answer(packet, control),
                permuted_scores=[
                    score(permuted, control_state, raw) for raw in options
                ],
                scores=[score(runtime, state, raw) for raw in options],
            )
        )
    return dict(
        id=item["id"],
        head=item["head"],
        candidates=item["candidates"],
        head_scores=[score(runtime, head, raw) for raw in options],
        head_permuted_scores=[score(permuted, control_head, raw) for raw in options],
        examples=examples,
    )


def validate_seal(pins):
    seal = read(OUT / "freeze.json")
    expect = {p + n for p in ("", "kaikki_") for n in ("emissions.json", "pixels.zip")}
    if (
        set(seal["files"]) != expect
        or seal["bindings"] != pins
        or any(digest(OUT / n) != h for n, h in seal["files"].items())
    ):
        raise ValueError("Invalid final release")
    return digest(OUT / "freeze.json")


@torch.inference_mode()
def freeze(fit_sha, permuted_sha, source_sha, panel_sha):
    from ilm.visual_lm.word_run_translation import WordRunTranslator
    from scripts.etym import word_translation_sources as corpus

    pins = bindings(fit_sha, permuted_sha, source_sha, panel_sha)
    if OUT.exists():
        return validate_seal(pins)
    fingerprint = sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    start = perf_counter()
    rt = WordRunTranslator.load(MODEL)
    permuted = WordRunTranslator.load(PERMUTED)
    if rt.runs != permuted.runs:
        raise ValueError("Matched target-ink control changed the output inventory")
    block = BlockTranslator.load(BLOCK_MODEL)
    prior = Translator.load(CONTROL_MODEL)
    loaded = perf_counter() - start
    with closing(
        sqlite3.connect(WORK / (fingerprint + ".sqlite"))
    ) as db, TemporaryDirectory(dir=EVIDENCE) as temp:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS images(cohort TEXT, sha TEXT, raw BLOB, PRIMARY KEY(cohort,sha));
            CREATE TABLE IF NOT EXISTS rows(cohort TEXT, id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(cohort,id));
        """)
        stage = Path(temp) / "release"
        stage.mkdir()
        ext = Packet(db, "external")
        dev = Packet(db, "kaikki")
        rows = []
        roster = [
            json.loads(line)
            for line in (SOURCE / "sources.jsonl").read_bytes().splitlines()
        ]
        for s, b in zip(corpus.inputs(), roster, strict=True):
            key = (s.id, s.domain, s.component, sha256(s.png).hexdigest())
            if key != (b["id"], b["domain"], b["component"], b["png_sha256"]):
                raise ValueError("Fresh source order or identity changed")
            rows.append(
                ext.once(
                    s.id, key, lambda: fresh_row(s, ext, rt, permuted, block, prior)
                )
            )
        if len(rows) != 128:
            raise ValueError("Incomplete external cohort")
        bind_exchange(rows)
        ext.finish(stage, "", rows)
        paired = []
        for item in corpus.kaikki_sources():
            paired.append(
                dev.once(
                    item["id"],
                    item,
                    lambda: sense_row(item, dev, rt, permuted, corpus.kaikki_png),
                )
            )
        if len(paired) != 204:
            raise ValueError("Incomplete paired development cohort")
        dev.finish(stage, "kaikki_", paired)
        files = {p.name: digest(p) for p in stage.iterdir()}
        times = {k: sum(r["seconds"][k] for r in rows) for k in rows[0]["seconds"]}
        save(
            stage / "freeze.json",
            dict(
                files=files,
                bindings=pins,
                external_sources=len(rows),
                kaikki_heads=len(paired),
                cpu_threads=1,
                model_load_seconds=loaded,
                invocation_seconds=perf_counter() - start,
                external_arm_seconds=times,
            ),
        )
        stage.rename(OUT)
    return validate_seal(pins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "permuted-fit", "preparation", "reservation"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            "Verified release",
            freeze(
                args.fit_sha256,
                args.permuted_fit_sha256,
                args.preparation_sha256,
                args.reservation_sha256,
            ),
            flush=True,
        )
