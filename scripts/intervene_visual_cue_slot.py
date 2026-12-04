"""Reference-assisted manipulation of the last memory position of the frozen native writer."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import resource
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import torch
from PIL import Image

from ilm.visual_lm import usage_writer as base
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import audit_visual_cue_words as audit
from scripts.assess_visual_usage import hashfile, require
from scripts.etym import prepare_kaikki_chinese_senses as data
from scripts.etym.audit_kaikki_translation_cues import stops
from scripts.write_visual_usage import draw_free, native, png

ROOT = data.ROOT
OUT = ROOT / "references/evidence/visual_cue_slot_intervention"
REG = ROOT / "references/visual_cue_slot_intervention_protocol.md"
MODEL = ROOT / "models/visual_cue_writer/genuine"
ARMS = ("native", "own", "mate", "absent")
TOL = 2e-5


def jsonbytes(x):
    return (
        json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def occurrences(seq, alpha):
    start = None
    for i in range(len(seq) + 1):
        if i < len(seq) and seq[i] in alpha:
            if start is None:
                start = i
        elif start is not None:
            yield seq[start:i], start, i
            start = None


def choose(seq, mate, alpha, index, exposures):
    opposed = {w for w, _, _ in occurrences(mate, alpha)}
    candidates = {}
    for word, start, end in occurrences(seq, alpha):
        if word in index and word not in opposed and word not in candidates:
            k = index[word]
            candidates[word] = dict(
                word=word, index=k, span=(start, end), train_exposures=exposures[k]
            )
    if not candidates:
        return None, 0
    return min(
        candidates.values(),
        key=lambda x: (x["train_exposures"], x["span"][0], x["index"]),
    ), len(candidates)


def cue_index(vocab, readings):
    excluded = stops()
    index = {}
    for i, word in enumerate(vocab):
        choices = [
            {c.lower() for c in readings[tile] if c.isascii() and c.isalpha()}
            for tile in word
        ]
        if (
            all(len(x) == 1 for x in choices)
            and "".join(next(iter(x)) for x in choices) not in excluded
        ):
            index[word] = i
    return index


@torch.inference_mode()
def slot_memories(net, src, own_index, mate_index):
    """Four memories for a single source. The slot and only the slot can differ."""
    require(
        len(src) == 1 and own_index != mate_index,
        "Expected one source and two distinct cues",
    )
    mem, mask, logits = net.source_features(src)
    p = (logits.float() / 0.5).softmax(-1)
    removed = logits.float().clone()
    removed[:, own_index] = -torch.inf
    q = (removed / 0.5).softmax(-1)
    values = net.cue_values
    slots = {
        "native": p @ values,
        "own": values[own_index : own_index + 1],
        "mate": values[mate_index : mate_index + 1],
        "absent": q @ values,
    }
    mask = torch.cat((mask, mask.new_zeros((1, 1))), dim=1)
    return {
        arm: (torch.cat((mem, net.cue_norm(slot)[:, None]), dim=1), mask)
        for arm, slot in slots.items()
    }, logits


def losses(net, memories, target_ids, span):
    targets = base.pad([(*target_ids, base.END)], "cpu").repeat(len(ARMS), 1)
    mem = torch.cat([memories[a][0] for a in ARMS])
    mask = torch.cat([memories[a][1] for a in ARMS])
    prev = torch.nn.functional.pad(targets[:, :-1], (1, 0), value=base.BOS)
    logits = net.decode(mem, mask, prev).float()
    addr = net.address[targets]
    logp = (
        logits.log_softmax(-1).gather(-1, addr.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    )
    cost = torch.where(
        addr >= 0,
        -logp - math.log1p(-base.ESCAPE),
        1024 * math.log(256) - math.log(base.ESCAPE),
    ).double()
    start, end = span
    return {
        a: dict(
            nll=float(v.mean()),
            total=float(v.sum()),
            word_nll=float(v[start:end].mean()),
            events=len(v),
        )
        for a, v in zip(ARMS, cost, strict=True)
    }


def free_with_memory(net, src, mem, mask):
    # Reuse the actual native greedy loop and physical stopping rule, replacing only encode().
    reader = SimpleNamespace(
        encode=lambda unused: (mem, mask), surfaces=net.surfaces, decode=net.decode
    )
    return base.Writer.free(reader, src)


class Images:
    def __init__(self, archive):
        self.archive = archive
        self.keys = set()

    def put(self, raw):
        h = sha256(raw).hexdigest()
        if h not in self.keys:
            self.archive.writestr(ZipInfo(h + ".png"), raw)
            self.keys.add(h)
        return h


def verify_inputs():
    pins = {
        audit.GEN
        / "freeze.json": "a8ecde646c81e37d418b24d7214d06a307b112271809e74ec9b4368df2225eb5",
        audit.OLD / "freeze.json": audit.OLD_SHA,
        audit.JOIN
        / "exact.jsonl.gz": "9848a8559dd9bd9261c433a51be32fbb54a240621e5bdcad3306b354921e9a20",
        audit.OUT
        / "rows.jsonl.gz": "cab86b21aa0ca48ad7b6d7b3c49edf0cdd4052feb0d4b67f7cf07276ca13ac20",
        MODEL
        / "fit.json": "daef8152b71bff28d6661f82c5cb88cd6370e34a71e1e3c4304d46b84e390d2a",
        data.RECEIPT: audit.source.PREP_SHA,
        audit.source.REG: audit.source.REG_SHA,
    }
    for path, h in pins.items():
        audit.verify(path, h)
    for directory in (audit.GEN, audit.OLD, MODEL):
        seal = audit.read(
            directory / ("fit.json" if directory == MODEL else "freeze.json")
        )
        for n, h in seal["files"].items():
            audit.verify(directory / n, h)
            pins[directory / n] = h
    for path in (
        Path(base.__file__),
        ROOT / "ilm/visual_lm/visual_cue_writer.py",
        ROOT / "scripts/write_visual_usage.py",
    ):
        h = audit.read(audit.GEN / "freeze.json")["bindings"][
            str(path.relative_to(ROOT))
        ]
        audit.verify(path, h)
        pins[path] = h
    for p in (REG, Path(__file__), Path(audit.__file__)):
        pins[p] = hashfile(p)
    return {str(p.relative_to(ROOT)): h for p, h in pins.items()}


def observe(row, net, inv, alpha, ownpng, images, orig):
    src = base.pad(
        [base.source(inv.ids_of(row["_head"]), inv.ids_of(row["_usage"]))], "cpu"
    )
    own, mate = row["selected"], row["mate_selected"]
    memories, logits = slot_memories(net, src, own["index"], mate["index"])
    probs = (logits / 0.5).softmax(-1)[0]
    row["original_weights"] = dict(
        own=float(probs[own["index"]]), mate=float(probs[mate["index"]])
    )
    require(
        int(logits.argmax()) == row["original_cue_index"],
        "Archived cue argmax mismatch",
    )
    require(
        math.isclose(
            float(probs.max()), row["original_top_weight"], abs_tol=TOL, rel_tol=TOL
        ),
        "Archived cue weight mismatch",
    )
    costs = {
        role: losses(net, memories, inv.ids_of(row[seq]), selection["span"])
        for role, seq, selection in (("own", "_target", own), ("mate", "_foil", mate))
    }
    new = ARMS[1:]
    mem = torch.cat([memories[a][0] for a in new])
    mask = torch.cat([memories[a][1] for a in new])
    replies = free_with_memory(net, src.repeat(len(new), 1), mem, mask)
    data_by_arm = {"native": (ownpng, orig["stop"], orig["length"])}
    data_by_arm.update(
        {a: draw_free(inv, r) for a, r in zip(new, replies, strict=True)}
    )
    outs = {}
    for arm, (raw, stop, length) in data_by_arm.items():
        surface = () if length == 0 else native(raw)[0]
        require(
            len(surface) == length
            and (stop == "eos" or stop == "cap" and length == 192),
            "Invalid stop/length",
        )
        complete, tail = audit.words(surface, alpha, stop == "eos")
        outs[arm] = dict(
            png=images.put(raw),
            stop=stop,
            length=length,
            own_word=own["word"] in complete,
            mate_word=mate["word"] in complete,
            own_unclosed=tail == own["word"] and own["word"] not in complete,
            own_exact=surface == row["_target"] and stop == "eos",
            mate_exact=surface == row["_foil"] and stop == "eos",
            own_cost=costs["own"][arm],
            mate_cost=costs["mate"][arm],
        )
    row["arms"] = outs


def summarize(rows):
    valid = [r for r in rows if "arms" in r]
    heads = {}
    for r in rows:
        heads.setdefault(r["head_id"], []).append(r)
    coverage = Counter(
        sum(r["selected"] is not None for r in pair) for pair in heads.values()
    )
    r = dict(
        heads=len(heads),
        usages=len(rows),
        individually_eligible=sum(x["selected"] is not None for x in rows),
        heads_by_eligible_sides={i: coverage[i] for i in (0, 1, 2)},
        analyzed_usages=len(valid),
        arms={},
        effects={},
    )
    for arm in ARMS:
        records = [x["arms"][arm] for x in valid]
        r["arms"][arm] = {
            k: sum(v[k] for v in records)
            for k in (
                "own_word",
                "mate_word",
                "own_exact",
                "mate_exact",
                "own_unclosed",
            )
        }
        r["arms"][arm].update(
            eos=sum(v["stop"] == "eos" for v in records),
            cap=sum(v["stop"] == "cap" for v in records),
            both_word_heads=sum(
                all(x["arms"][arm]["own_word"] for x in pair)
                for pair in heads.values()
                if "arms" in pair[0]
            ),
            both_exact_heads=sum(
                all(x["arms"][arm]["own_exact"] for x in pair)
                for pair in heads.values()
                if "arms" in pair[0]
            ),
        )
        for role in ("own_cost", "mate_cost"):
            for what in ("nll", "word_nll"):
                r["arms"][arm][role + "_" + what] = (
                    mean(v[role][what] for v in records) if records else None
                )
    for ref in ("mate", "absent", "native"):
        paired = [(x["arms"]["own"], x["arms"][ref]) for x in valid]
        effects = {}
        for name, fn in (
            ("complete", lambda v: v["own_cost"]["nll"]),
            ("word", lambda v: v["own_cost"]["word_nll"]),
            ("mate_complete", lambda v: v["mate_cost"]["nll"]),
            ("own_minus_mate", lambda v: v["own_cost"]["nll"] - v["mate_cost"]["nll"]),
        ):
            diffs = [fn(b) - fn(a) for a, b in paired]
            effects[name] = dict(
                mean_nll_reduction=mean(diffs) if diffs else None,
                improved=sum(d > TOL for d in diffs),
                worse=sum(d < -TOL for d in diffs),
                tie=sum(abs(d) <= TOL for d in diffs),
            )
        for k in ("own_word", "own_exact"):
            effects[k] = dict(
                gains=sum(a[k] and not b[k] for a, b in paired),
                losses=sum(b[k] and not a[k] for a, b in paired),
            )
        r["effects"][ref] = effects
    return r


def write_examples(stage, rows, pairs, chosen):
    example_ids = {}
    with ZipFile(stage / "pixels.zip") as archive, ZipFile(
        stage / "specimens.zip", "w"
    ) as z:
        for name, i in chosen.items():
            if i is None:
                example_ids[name] = None
                continue
            row = rows[i]
            example_ids[name] = row["id"]
            other = rows[pairs[row["mate_id"]]]
            z.writestr(ZipInfo(name + "/case.json"), jsonbytes(row))
            pictures = dict(
                head=row["head_png"],
                usage=row["usage_png"],
                mate_usage=other["usage_png"],
                target=row["target_png"],
                mate_target=row["mate_target_png"],
                cue=row["cue_png"],
                mate_cue=other["cue_png"],
            )
            pictures.update({a: row["arms"][a]["png"] for a in ARMS})
            for label, h in pictures.items():
                z.writestr(
                    ZipInfo(name + "/" + label + ".png"), archive.read(h + ".png")
                )
    return example_ids


@torch.inference_mode()
def produce(stage, pins, started):
    def lines(path):
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f]

    current = audit.read(audit.GEN / "emissions.json")["cases"]
    initial = audit.read(audit.OLD / "emissions.json")["cases"]
    attached = lines(audit.JOIN / "exact.jsonl.gz")
    traces = lines(audit.OUT / "rows.jsonl.gz")
    require(
        len(current) == len(initial) == len(attached) == 204 and len(traces) == 408,
        "Incomplete joined inputs",
    )
    vocab = [tuple(w) for w in audit.read(MODEL / "cue_words.json")]
    exposures = Counter(
        idx
        for line in lines(MODEL / "training.jsonl.gz")
        for idx in line["labels"]
        if idx >= 0
    )
    # Zero observed exposures, if any, remain eligible TRAIN inventory words at frequency zero.
    require(
        sum(exposures.values()) == 57389
        and all(0 <= i < len(vocab) for i in exposures),
        "Changed genuine cue exposures",
    )
    readings = data.readings()
    alpha = {k for k, v in readings.items() if any(c.isalpha() for c in v)}
    index = cue_index(vocab, readings)
    net, inv = CueWriter.load(MODEL)
    require(tuple(vocab) == net.cue_words, "Different ordering in loaded cue inventory")
    rows = []
    bank = {}
    with ZipFile(audit.GEN / "pixels.zip") as new, ZipFile(
        audit.OLD / "pixels.zip"
    ) as old, ZipFile(stage / "pixels.zip", "w") as archive:
        images = Images(archive)

        def get(z, h):
            raw = z.read(h + ".png")
            require(sha256(raw).hexdigest() == h, "Original image hash mismatch")
            return raw

        def picture(z, h):
            raw = get(z, h)
            seq, tiles = native(raw)
            bank.update(tiles)
            return raw, seq

        for c, o, r in zip(current, initial, attached, strict=True):
            require(
                c["id"] == o["id"] == r["id"] and c["head"] == o["head"],
                "Mismatched head",
            )
            hraw, hseq = picture(new, c["head"])
            pair = []
            targets = []
            for q, oq, ref in zip(
                c["examples"], o["examples"], r["examples"], strict=True
            ):
                require(
                    q["id"] == oq["id"] == ref["id"] and q["png"] == oq["png"],
                    "Mismatched usage",
                )
                u, seq = picture(new, q["png"])
                target = o["candidates"][ref["target"]]["png"]
                t, gold = picture(old, target)
                trace = traces[len(rows) + len(pair)]
                require(
                    (trace["id"], trace["head_id"], trace["target_png"])
                    == (q["id"], c["id"], target),
                    "Historical trace mismatch",
                )
                source = q["cue_traces"]["true_cue"]
                f = q["arms"]["true_cue"]
                require(
                    trace["true_cue"]["cue_index"] == source["cue_index"]
                    and tuple(source["cue_word"]) == vocab[source["cue_index"]]
                    and f["png"]
                    == trace["true_cue"]["png"]
                    == ref["arms"]["true_cue"]["png"],
                    "Wrong native control",
                )
                pair.append(
                    dict(
                        id=q["id"],
                        head_id=c["id"],
                        head_png=c["head"],
                        usage_png=q["png"],
                        target_png=target,
                        original_cue_index=source["cue_index"],
                        original_top_weight=source["slot_weight"],
                        _head=hseq,
                        _usage=seq,
                        _target=gold,
                        _usage_raw=u,
                        _trace=trace,
                        _native=f,
                    )
                )
                targets.append((t, gold))
            require(
                len(pair) == 2 and targets[0][1] != targets[1][1],
                "Invalid paired targets",
            )
            for i, row in enumerate(pair):
                mate = pair[1 - i]
                own, n = choose(
                    row["_target"], mate["_target"], alpha, index, exposures
                )
                row.update(
                    selected=own,
                    eligible_words=n,
                    mate_id=mate["id"],
                    _foil=mate["_target"],
                    mate_target_png=mate["target_png"],
                )
                require(
                    row["_trace"]["mate_target_png"] == mate["target_png"],
                    "Wrong opposing target",
                )
            eligible = all(r["selected"] is not None for r in pair)
            for i, row in enumerate(pair):
                row["mate_selected"] = pair[1 - i]["selected"]
                row["analyzed"] = eligible
                if eligible:
                    raw, gold = targets[i]
                    selected = row["selected"]
                    start, end = selected["span"]
                    with Image.open(BytesIO(raw)) as im:
                        crop = png(im.crop((32 * start, 0, 32 * end, 32)))
                    require(native(crop)[0] == selected["word"], "Cue crop changed")
                    row["cue_png"] = images.put(crop)
                    for im in (raw, hraw, row["_usage_raw"]):
                        images.put(im)
            rows.extend(pair)
        inv.add(bank, bank)
        net.update_ink(inv)
        for i, row in enumerate(rows):
            if row["analyzed"]:
                f = row["_native"]
                observe(row, net, inv, alpha, get(new, f["png"]), images, f)
            for key in [k for k in row if k.startswith("_")]:
                del row[key]
            if (i + 1) % 64 == 0:
                print("Processed", i + 1, "of", len(rows), flush=True)
    result = summarize(rows)
    chosen = {
        k: None
        for k in (
            "first_exact_success",
            "first_exact_failure",
            "first_word_success",
            "first_word_failure",
        )
    }
    for i, row in enumerate(rows):
        if row["analyzed"]:
            own = row["arms"]["own"]
            for measure in ("word", "exact"):
                key = (
                    "first_"
                    + measure
                    + ("_success" if own["own_" + measure] else "_failure")
                )
                if chosen[key] is None:
                    chosen[key] = i
    result["specimens"] = write_examples(
        stage, rows, {r["id"]: i for i, r in enumerate(rows)}, chosen
    )
    (stage / "rows.jsonl.gz").write_bytes(
        gzip.compress(b"".join(jsonbytes(x) for x in rows), mtime=0)
    )
    result.update(
        pins=pins,
        files={
            n: hashfile(stage / n)
            for n in ("pixels.zip", "rows.jsonl.gz", "specimens.zip")
        },
        seconds=monotonic() - started,
        threads=torch.get_num_threads(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        native_archive="Archived ordinary free control from original genuine writer",
        batch="Three interventions per single source in own, mate, absent order",
    )
    (stage / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    import fcntl

    argparse.ArgumentParser(description=__doc__).parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = monotonic()
    work = ROOT / "artifacts/visual_cue_slot_intervention"
    work.mkdir(exist_ok=True, parents=True)
    with (work / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = verify_inputs()
        if not OUT.exists():
            with TemporaryDirectory(dir=OUT.parent) as tmp:
                stage = Path(tmp) / "release"
                stage.mkdir()
                produce(stage, pins, started)
                stage.rename(OUT)
        result = audit.read(OUT / "result.json")
        require(
            result["pins"] == pins
            and result["files"]
            == {
                n: hashfile(OUT / n)
                for n in ("pixels.zip", "rows.jsonl.gz", "specimens.zip")
            },
            "Inconsistent existing output",
        )
        print("Verified", hashfile(OUT / "result.json"), flush=True)


if __name__ == "__main__":
    main()
