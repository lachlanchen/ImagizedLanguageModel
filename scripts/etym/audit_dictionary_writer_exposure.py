"""Independent accounting for the matched broad and repeated dictionary writers."""

from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import random
import struct

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
OUT = ROOT / "references/evidence/dictionary_writer_training_audit"
BASE = ROOT / "models/visual_usage_writer"
OLD = data.PUBLIC / "train.senses.jsonl.gz"
EXTRA = ROOT / "datasets/ilm_etym/zh/usage_lexicon_extra.jsonl.gz"
PREP = ROOT / "references/evidence/visual_usage_lexicon/preparation.json"
H = data.native.hashfile


def require(result, reason):
    if not result:
        raise ValueError(reason)


def obj(p):
    return json.loads(p.read_bytes())


@dataclass(frozen=True, slots=True)
class Source:
    rid: str | None
    source: bytes
    head: bytes
    target: bytes
    source_tiles: int
    target_tiles: int
    unknown_source: int
    escape_target: int
    unknown_prefix: int
    address: tuple


def inventory():
    with gzip.open(BASE / "ink.bin.gz", "rb") as f:
        native = [sha256(b).hexdigest() for b in iter(lambda: f.read(1024), b"")]
    original_shapes = set(native)
    target_shapes = {native[i - 7] for i in obj(BASE / "output.json")}
    colors = obj(data.PUBLIC / "characters.json")
    rep = {k: i for i, k in enumerate(sorted(set(colors.values())))}
    codes = {c: struct.pack("<H", rep[k]) for c, k in colors.items()}
    known = {c for c, k in colors.items() if k in original_shapes}
    output = {c for c, k in colors.items() if k in target_shapes}
    return colors, codes, known, output


def population():
    require(H(EXTRA) == obj(PREP)["extra_sha256"], "Changed released supplement")
    require(
        H(OLD) == obj(PREP)["original_files"][OLD.name], "Changed original dictionary"
    )
    base = obj(data.RECEIPT)["files"]
    for f in ("characters.json", "train.jsonl.gz"):
        require(H(data.PUBLIC / f) == base[f], "Changed " + f)
    colors, codes, known, output = inventory()
    missing = {}

    def sequence(text):
        return sha256(b"".join(codes[c] for c in text)).digest()

    def row(h, x, g, loc, rid=None):
        return Source(
            rid,
            sha256(sequence(h) + sequence(x)).digest(),
            sequence(h),
            sequence(g),
            len(h) + len(x),
            len(g),
            sum(c not in known for c in h + x),
            sum(c not in output for c in g),
            sum(c not in known for c in g),
            tuple(loc),
        )

    old = [
        row(r["head"], "", g, loc)
        for r in data.native.read_rows(OLD)
        for g, loc in zip(r["candidates"], r["locators"], strict=True)
    ]
    dictionary = list(old)
    for r in data.native.read_rows(EXTRA):
        g = r["gloss"]
        for c in g:
            if c not in output:
                missing[colors[c]] = None
        dictionary.append(row(r["head"], "", g, r["loc"]))
    usage = [
        row(r["head"], r["example"], r["gloss"], r["loc"], r["id"])
        for r in data.native.read_rows(data.PUBLIC / "train.jsonl.gz")
    ]
    require(
        (len(old), len(dictionary), len(usage)) == (27583, 158173, 36808),
        "Roster mismatch",
    )
    summary = {}
    for k, group in (("old", old), ("all_dictionary", dictionary), ("usage", usage)):
        summary[k] = dict(
            rows=len(group),
            unique_heads=len({r.head for r in group}),
            unique_inputs=len({r.source for r in group}),
            unique_gloss_images=len({r.target for r in group}),
            unknown_head_or_usage_tiles=sum(r.unknown_source for r in group),
            affected_inputs=sum(r.unknown_source > 0 for r in group),
            unsupported_target_tiles=sum(r.escape_target for r in group),
            affected_targets=sum(r.escape_target > 0 for r in group),
            native_target_tiles=sum(r.target_tiles for r in group),
        )
    summary["extra_distinct_unsupported_target_ink"] = len(missing)
    return dictionary, usage, summary


def cycle(n, seed):
    rng = random.Random(seed)
    order = list(range(n))
    while True:
        rng.shuffle(order)
        yield from order


def schedule(n):
    dictionary = cycle(n, 20261209)
    usages = cycle(36808, 20261210)
    remain = 158173
    for _ in range(824):
        for _ in range(4):
            draw = list(islice(dictionary, min(48, remain)))
            remain -= len(draw)
            yield "dictionary", draw
        yield "usage", list(islice(usages, 48))
    require(remain == 0, "Incomplete dictionary pass")


MODELS = ROOT / "models/visual_dictionary_writer"
ARMS = ("broad", "repeated")


def encode(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def metric(batch):
    b = len(batch)
    source = [r.source_tiles + 2 for r in batch]
    target = [r.target_tiles + 1 for r in batch]
    s, t = max(source), max(target)
    return dict(
        rows=b,
        source_events=sum(source),
        target_events=sum(target),
        new_source_cells=sum(r.unknown_source for r in batch),
        new_source_rows=sum(r.unknown_source > 0 for r in batch),
        escape_target_cells=sum(r.escape_target for r in batch),
        escape_target_rows=sum(r.escape_target > 0 for r in batch),
        padded_source=b * s,
        padded_target=b * t,
        encoder_pairs=b * s * s,
        decoder_pairs=b * t * t,
        cross_pairs=b * s * t,
    )


def audit_arm(arm, rows, usage, summary, comparison):
    d = MODELS / arm
    fit = obj(d / "fit.json")
    require(
        H(d / "fit.json") == comparison["fit_sha256"][arm]
        and fit["arm"] == arm
        and fit["pins"] == comparison["pins"],
        "Changed arm receipt",
    )
    for name, h in fit["files"].items():
        require(H(d / name) == h, "Changed terminal " + name)
    for name in ("architecture.json", "output.json", "ink.bin.gz"):
        require(fit["files"][name] == H(BASE / name), "Changed parent asset " + name)
    banks = {"dictionary": rows, "usage": usage}
    for kind, records in banks.items():
        h = sha256()
        for r in records:
            h.update(encode([r.rid, r.address]))
        require(h.hexdigest() == fit["address_sha256"][kind], "Roster addresses differ")
        s = summary[
            "usage"
            if kind == "usage"
            else ("all_dictionary" if arm == "broad" else "old")
        ]
        expected = fit["census"][kind]
        require(
            (
                len(records),
                s["unique_heads"],
                s["unique_inputs"],
                s["unique_gloss_images"],
            )
            == tuple(
                expected[k]
                for k in (
                    "rows",
                    "distinct_heads",
                    "distinct_inputs",
                    "distinct_targets",
                )
            ),
            "Image census differs",
        )
    planned = list(schedule(len(rows)))
    require(
        sha256(encode(planned)).hexdigest() == fit["schedule_sha256"],
        "Different sampler schedule",
    )
    totals = {k: Counter() for k in banks}
    draws = {k: [] for k in banks}
    addresses = {k: sha256() for k in banks}
    steps = Counter()
    last = 0.0
    cuda_sum = 0.0
    escapes = Counter()
    for i, ((kind, draw), r) in enumerate(
        zip(planned, data.native.read_rows(d / "training.jsonl.gz"), strict=True), 1
    ):
        require(
            (r["step"], r["kind"], r["indices"]) == (i, kind, draw),
            "Wrong exposure at " + str(i),
        )
        expected_rate = (
            0.00015 * i / 160
            if i <= 160
            else 0.000015 + 0.0000675 * (1 + math.cos(math.pi * (i - 160) / 3960))
        )
        require(
            math.isclose(r["lr"], expected_rate, rel_tol=2e-14), "Wrong learning rate"
        )
        batch = [banks[kind][j] for j in draw]
        counts = metric(batch)
        require(
            all(r[k] == v for k, v in counts.items()),
            f"Different source/target or padding counts, {kind} step {i}",
        )
        for sample in batch:
            addresses[kind].update(encode([sample.rid, sample.address]))
            escapes[kind] += sample.unknown_prefix
        require(
            all(
                math.isfinite(r[k]) and r[k] >= 0
                for k in ("cuda_ms", "grad_norm", "loss")
            )
            and last <= r["seconds"] <= fit["seconds"],
            "Invalid metrics",
        )
        last = r["seconds"]
        cuda_sum += r["cuda_ms"]
        steps[kind] += 1
        totals[kind].update(counts)
        draws[kind].extend(draw)
    require(
        totals == fit["totals"]
        and math.isclose(cuda_sum / 1000, fit["cuda_seconds"], rel_tol=1e-13),
        "Totals differ",
    )
    for kind, order in draws.items():
        n = len(banks[kind])
        require(
            all(
                len(set(order[o : o + n])) == len(order[o : o + n])
                for o in range(0, len(order), n)
            ),
            "Repeated row within shuffle",
        )
    require(
        sha256(encode(draws["usage"])).hexdigest()
        == comparison["usage_schedule_sha256"],
        "Unmatched usage shuffle",
    )
    require(
        steps == {"dictionary": 3296, "usage": 824},
        "Incomplete steps",
    )
    require(
        fit["parameters"] == 3842258
        and fit["seed"] == 20261209
        and fit["checkpoint_interval"] == 128
        and fit["cpu_threads"] <= 2
        and len(fit["cpu_affinity"]) <= 2
        and fit["peak_gpu_bytes"]["reserved"] <= 22 * 2**30,
        "Resource or fit configuration differs",
    )
    return dict(
        steps=steps,
        totals=totals,
        ordered_presentations_sha256={k: h.hexdigest() for k, h in addresses.items()},
        native_unknown_teacher_forced_prefix_cells=escapes,
        dictionary_cycles_and_residual=divmod(len(draws["dictionary"]), len(rows)),
        unique_dictionary_indices=len(set(draws["dictionary"])),
        unique_usage_indices=len(set(draws["usage"])),
        schedule_sha256=fit["schedule_sha256"],
        seconds=fit["seconds"],
        cuda_seconds=fit["cuda_seconds"],
        peak_gpu_reserved_bytes=fit["peak_gpu_bytes"]["reserved"],
        host_cgroup=fit["cgroup"],
    )


def sample_probes():
    picks = {
        "dictionary": {i * (27583 - 1) // 127 for i in range(128)},
        "usage": {i * (36808 - 1) // 127 for i in range(128)},
    }
    dictionary = (
        (r["head"], "", g) for r in data.native.read_rows(OLD) for g in r["candidates"]
    )
    usages = (
        (r["head"], r["example"], r["gloss"])
        for r in data.native.read_rows(data.PUBLIC / "train.jsonl.gz")
    )
    keys = obj(data.PUBLIC / "characters.json")
    palette = data.palette()
    source = {}
    for kind, records in (("dictionary", dictionary), ("usage", usages)):
        probes = []
        for i, record in enumerate(records):
            if i not in picks[kind]:
                continue
            sequences = []
            for text in record:
                k = tuple(keys[c] for c in text)
                if k:
                    restored = data.read_strip(data.strip(k, palette))
                    require(k == restored, "Probe pixel mismatch")
                    k = restored
                sequences.append(k)
            probes.append(sequences)
        require(len(probes) == 128, "Missing TRAIN probe")
        source[kind] = probes
    return source, palette


def cpu_probe(path, source, palette):
    import torch
    from ilm.visual_lm import usage_writer as motor
    from scripts.etym.audit_matched_cue_writer import tensor_hash

    net, inv = motor.Writer.load(path)
    checkpoint = tensor_hash(net.state_dict())
    inv.add(
        {key for group in source.values() for p in group for s in p for key in s},
        palette,
    )
    net.update_ink(inv)
    report = {}
    with torch.inference_mode():
        for kind, rows in source.items():
            nats = []
            for h, x, g in rows:
                src = torch.tensor(
                    [[motor.DEFINE, *inv.ids_of(h), motor.SEP, *inv.ids_of(x)]]
                )
                mem, mask = net.encode(src)
                target = inv.ids_of(g)
                logits = net.decode(mem, mask, torch.tensor([[motor.BOS, *target]]))[
                    0
                ].float()
                logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
                total = 0.0
                for t, idx in enumerate((*target, motor.END)):
                    out = int(net.address[idx])
                    if out < 0:
                        total += 1024 * math.log(256) - math.log(motor.ESCAPE)
                    else:
                        total -= float(logp[t, out]) + math.log1p(-motor.ESCAPE)
                nats.append(total / (len(target) + 1))
            report[kind] = math.fsum(nats) / len(nats)
    return report, checkpoint


def main(seal):
    import os
    import torch

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
        and len(os.sched_getaffinity(0)) == 1,
        "Run on one CPU with CUDA hidden",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(H(MODELS / "comparison.json") == seal, "Changed terminal comparison")
    comp = obj(MODELS / "comparison.json")
    for name, expected in comp["pins"].items():
        if name == "references/evidence/visual_dictionary_assessment/reservation.json":
            require(
                expected
                == "c79c40baa9ab78bad4269e706efc5b7e8e9c00987d0eb63afced6e655a50100a",
                "Changed published reservation binding",
            )
        else:
            require(H(ROOT / name) == expected, "Changed producer input " + name)
    rows, usage, summary = population()
    source, palette = sample_probes()
    initial, state = cpu_probe(BASE, source, palette)
    require(state == comp["initial_sha256"], "Starting weights differ")
    results = {}
    for arm in ARMS:
        fit = obj(MODELS / arm / "fit.json")
        results[arm] = audit_arm(
            arm, rows if arm == "broad" else rows[:27583], usage, summary, comp
        )
        terminal, sha = cpu_probe(MODELS / arm, source, palette)
        require(sha == fit["terminal_sha256"], "Restored terminal state differs")
        results[arm].update(
            cpu_final_gloss_nats=terminal,
            cpu_minus_gpu_probe={
                stage: {k: v[k] - fit["probe_" + stage][k] for k in v}
                for stage, v in (("initial", initial), ("final", terminal))
            },
        )
    require(
        results["broad"]["ordered_presentations_sha256"]["usage"]
        == results["repeated"]["ordered_presentations_sha256"]["usage"],
        "Usage source order differs between conditions",
    )
    require(
        sum(r["seconds"] for r in results.values()) == comp["seconds_total"] <= 2700,
        "Time limit",
    )
    receipt = dict(
        comparison_sha256=seal,
        code_sha256=H(Path(__file__)),
        fit_sha256=comp["fit_sha256"],
        weights_sha256=comp["weights_sha256"],
        train_population=summary,
        initial_sha256=state,
        cpu_initial_gloss_nats=initial,
        arms=results,
        scope="Original TRAIN targets, opaque source rows, release pins and device ledger. The held reservation was checked by published SHA only.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "training.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print("Audit", H(OUT / "training.json"), flush=True)


def held(freeze_sha):
    from io import BytesIO
    import os
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    from PIL import Image

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
        and len(os.sched_getaffinity(0)) == 1,
        "Use one CPU",
    )
    release = ROOT / "references/evidence/visual_dictionary_writer"
    require(H(release / "freeze.json") == freeze_sha, "Wrong external freeze")
    f = obj(release / "freeze.json")
    for folder, binding in ((ROOT, f["bindings"]), (release, f["files"])):
        for name, h in binding.items():
            require(H(folder / name) == h, "Changed held archive binding " + name)
    src = obj(ROOT / "references/evidence/kaikki_word_plan_inputs/sources.json")[
        "cases"
    ][0]
    first = obj(release / "emissions.json")["cases"][0]
    require(
        src["id"] == first["id"]
        and src["head"] == first["head"]
        and len(src["examples"]) == 2,
        "Wrong first source",
    )
    _, _, known, _ = inventory()
    chars = obj(data.PUBLIC / "characters.json")
    trained = {chars[c] for c in known}
    entries = []
    with ZipFile(release / "pixels.zip") as z, TemporaryDirectory() as temp:
        temp = Path(temp)

        def read(h):
            raw = z.read(h + ".png")
            require(sha256(raw).hexdigest() == h, "PNG digest differs")
            return raw

        head = read(src["head"])
        (temp / "h.png").write_bytes(head)
        with Image.open(BytesIO(head)) as im:
            hseq = data.read_strip(im)
        for s, r in zip(src["examples"], first["examples"], strict=True):
            require((s["id"], s["png"]) == (r["id"], r["png"]), "Wrong usage")
            usage = read(s["png"])
            with Image.open(BytesIO(usage)) as im:
                xseq = data.read_strip(im)
            (temp / "x.png").write_bytes(usage)
            for arm in ARMS:
                args = [
                    sys.executable,
                    "-m",
                    "scripts.write_visual_usage",
                    "--model",
                    str(MODELS / arm),
                    "--mode",
                    "conditioned",
                    "--device",
                    "cpu",
                    "--head",
                    str(temp / "h.png"),
                    "--example",
                    str(temp / "x.png"),
                    "--output",
                    str(temp / "answer.png"),
                    "--trace",
                    str(temp / "trace.json"),
                ]
                subprocess.run(args, cwd=ROOT, check=True)
                measured = (temp / "answer.png").read_bytes()
                expected = r["arms"][arm]
                info = obj(temp / "trace.json")
                require(measured == read(expected["png"]), "CLI result differs")
                require(
                    info
                    == dict(
                        mode="conditioned",
                        stop=expected["stop"],
                        length=expected["length"],
                    ),
                    "Stop or length differs",
                )
                with Image.open(BytesIO(measured)) as im:
                    if info["length"]:
                        require(
                            len(data.read_strip(im)) == info["length"], "Optical length"
                        )
                    else:
                        require(
                            im.mode == "L"
                            and im.size == (1, 32)
                            and im.getextrema() == (255, 255),
                            "Invalid blank",
                        )
                entries.append(
                    dict(
                        id=r["id"],
                        source_png=s["png"],
                        arm=arm,
                        png=expected["png"],
                        stop=info["stop"],
                        length=info["length"],
                        source_unseen_tiles=sum(
                            k not in trained for k in (*hseq, *xseq)
                        ),
                    )
                )
    receipt = dict(
        freeze_sha256=freeze_sha,
        files=f["files"],
        bindings_verified=len(f["bindings"]),
        source_index=0,
        head_id=src["id"],
        head_png=src["head"],
        replays=entries,
        training_audit_sha256=H(OUT / "training.json"),
        cli_sha256=H(ROOT / "scripts/write_visual_usage.py"),
        scope="First two source-ordered usages, both terminal conditions; only original input and emitted pixels, no attachments or grades.",
    )
    (OUT / "held_cli.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified four CLI answers", H(OUT / "held_cli.json"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", help="Authenticated terminal TRAIN comparison SHA")
    mode.add_argument("--freeze", help="Authenticated CPU development emission seal")
    args = parser.parse_args()
    if args.seal:
        main(args.seal)
    else:
        held(args.freeze)
