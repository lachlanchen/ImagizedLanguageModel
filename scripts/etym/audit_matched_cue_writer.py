"""Audit the matched neural cue fits and run the public CLI solely on TRAIN strips."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re

from PIL import Image

from scripts.etym import audit_kaikki_translation_cues as qualification
from scripts.etym import matched_cue_supervision as matched
from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
OUT = ROOT / "references/evidence/matched_cue_writer_audit"
SEED = 20261207
PAIR_SHA = "9db695ccbdd406bdd056d7302ed8a220c2d72ffddc93ca76ef43829478e71828"
PRIMARY = ROOT / "models/visual_usage_writer"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_training():
    """Recover broad cue targets from optical runs without using the trainer's target builder."""
    check(
        data.native.hashfile(matched.RECEIPT) == PAIR_SHA, "Changed native cue roster"
    )
    paired = matched.load()
    rows = list(data.train())
    paired_ids = {r.row_id for r in paired.rows}
    chars = defaultdict(set)
    for visible, truth in zip(
        rows, data.native.read_rows(data.PUBLIC / "train.jsonl.gz"), strict=True
    ):
        check(visible["id"] == truth["id"], "TRAIN row order differs")
        for name in ("gloss", "translation"):
            for k, c in zip(visible[name] or (), truth[name] or "", strict=True):
                if c.isalpha():
                    chars[k].add(c)
    alpha = {}
    for k, cs in chars.items():
        ascii_letters = {c.lower() for c in cs if c.isascii()}
        alpha[k] = next(iter(ascii_letters)) if len(ascii_letters) == 1 else "é"
    stop = qualification.stops()

    @lru_cache(None)
    def words(tiles):
        txt = "".join(alpha.get(k, " ") for k in tiles)
        return tuple(
            tiles[m.start() : m.end()]
            for m in re.finditer(r"[a-zé]+", txt)
            if m[0].isascii() and len(m[0]) >= 3 and m[0] not in stop
        )

    broad = {}
    for i, r in enumerate(rows):
        if r["id"] not in paired_ids and r["translation"]:
            in_translation = set(words(r["translation"]))
            word = next((w for w in words(r["gloss"]) if w in in_translation), None)
            if word:
                broad[i] = word
    check(len(broad) == 18425, "Broad target count differs")
    vocab = sorted(set(broad.values()) | {r.true_word for r in paired.rows})
    return rows, paired, broad, vocab


def png(seq, palette):
    img = data.strip(seq, palette) if seq else Image.new("L", (1, 32), 255)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def probe(net, inv, paired, vocab):
    """Score the first 128 sides one at a time with an ordinary CPU FP32 decoder."""
    import torch
    from ilm.visual_lm import usage_writer as motor

    lookup = {w: i for i, w in enumerate(vocab)}
    net.eval()
    counts = Counter()
    nats = []
    with torch.inference_mode():
        for r in paired.rows[:128]:
            observed = []
            # Round trip the authentic input and target strips independently of the trainer.
            for seq in (r.head, r.example, r.gloss):
                with Image.open(BytesIO(png(seq, paired.palette))) as im:
                    keys = data.read_strip(im)
                    check(keys == seq, "TRAIN PNG replay differs")
                    observed.append(inv.ids_of(keys))
            h, x, g = observed
            inputs = torch.tensor([[motor.DEFINE, *h, motor.SEP, *x]])
            memory, mask, logits = net.encode_with_cue(inputs)
            pred = int(logits[0].argmax())
            counts["true"] += pred == lookup[r.true_word]
            counts["exchanged"] += pred == lookup[r.exchanged_word]
            target = torch.tensor([*g, motor.END])
            prev = torch.tensor([[motor.BOS, *g]])
            out = net.decode(memory, mask, prev)[0].float()
            addr = net.address[target]
            check(bool((addr >= 0).all()), "Unexpected unknown TRAIN target")
            cost = torch.logsumexp(out, dim=1) - out[torch.arange(len(target)), addr]
            nats.append(float(cost.double().mean()) - math.log1p(-motor.ESCAPE))
    return dict(
        rows=len(nats),
        true_correct=counts["true"],
        exchanged_correct=counts["exchanged"],
        mean_definition_nats=math.fsum(nats) / len(nats),
    )


MODEL = ROOT / "models/visual_cue_writer"
ARMS = ("genuine", "exchanged")
STEPS = 2048
FROZEN_RESERVATION = "6a2ed7ae4a31e67fa4c8d1dddc5e4950e475e78913b04d72028628e8f0437857"
hashfile = data.native.hashfile


def encoded(obj):
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


def getjson(path):
    return json.loads(path.read_bytes())


def draws(length, rng):
    items = list(range(length))
    while True:
        rng.shuffle(items)
        yield from items


def audit_steps(rows, paired, broad, words, ledgers, comp, fits):
    import random
    from itertools import islice

    index = {r["id"]: i for i, r in enumerate(rows)}
    wi = {w: i for i, w in enumerate(words)}
    sides = [
        (index[s.row_id], wi[s.true_word], wi[s.exchanged_word]) for s in paired.rows
    ]
    broad_label = [wi[broad[i]] if i in broad else -1 for i in range(len(rows))]
    rng = random.Random(SEED)
    rehearsal, pair = draws(len(rows), rng), draws(len(sides) // 2, rng)
    schedule = []
    examples_seen = {"rehearsal": set(), "paired": set()}
    totals = Counter()
    exposure = sha256()
    max_loss_difference = 0.0
    for step in range(1, STEPS + 1):
        if step % 2:
            kind = "rehearsal"
            draw = list(islice(rehearsal, 48))
            source = draw
            labels = [broad_label[i] for i in source]
            swapped = labels
            coefficient = 0.4
        else:
            kind = "paired"
            draw = list(islice(pair, 16))
            selected = [s for i in draw for s in sides[2 * i : 2 * i + 2]]
            source, labels, swapped = map(list, zip(*selected, strict=True))
            coefficient = 1.0
            check(
                all(a != b for a, b in zip(labels, swapped, strict=True)),
                "Cue exchange unchanged",
            )
        schedule.append([kind, draw])
        examples_seen[kind].update(draw)
        labelled = sum(y >= 0 for y in labels)
        events = sum(len(rows[i]["gloss"]) + 1 for i in source)
        warm = (
            step / 100
            if step <= 100
            else 0.55 + 0.45 * math.cos(math.pi * (step - 100) / 1948)
        )
        rates = [0.00015 * warm, 0.0008 * warm]
        for arm, expected in zip(ARMS, (labels, swapped), strict=True):
            r = ledgers[arm][step - 1]
            check(
                (
                    r["step"],
                    r["kind"],
                    r["draw"],
                    r["source_indices"],
                    r["labels"],
                    r["events"],
                    r["labelled"],
                )
                == (step, kind, draw, source, expected, events, labelled),
                f"Inconsistent {arm} step {step}",
            )
            check(
                all(
                    math.isclose(x, y, rel_tol=1e-14)
                    for x, y in zip(r["rates"], rates, strict=True)
                ),
                "Rates differ",
            )
            check(
                all(
                    math.isfinite(r[k]) and r[k] >= 0
                    for k in ("cue_ce", "gloss_nll", "loss", "grad_norm")
                ),
                "Invalid metric",
            )
            err = abs(r["loss"] - (r["gloss_nll"] + coefficient * r["cue_ce"]))
            max_loss_difference = max(max_loss_difference, err)
            check(
                0 <= r["correct_cues"] <= labelled
                and 0 <= r["seconds"] <= fits[arm]["seconds"],
                "Invalid train ledger",
            )
            if step > 1:
                check(
                    r["seconds"] >= ledgers[arm][step - 2]["seconds"],
                    "Nonmonotonic training clock",
                )
        check(Counter(labels) == Counter(swapped), "Batch label marginal differs")
        # Source order, native words, and both label assignments can all be recovered from
        # this transcript and the two immutable training dictionaries.
        exposure.update(
            encoded([step, [rows[i]["id"] for i in source], labels, swapped])
        )
        totals.update(
            {
                "steps": 1,
                kind + "_examples_per_arm": len(source),
                "target_events_per_arm": events,
                "cue_events_per_arm": labelled,
            }
        )
    schedule_sha = sha256(encoded(schedule)).hexdigest()
    check(
        dict(totals) == comp["matched"] and schedule_sha == comp["schedule_sha256"],
        "Comparison differs",
    )
    for arm, f in fits.items():
        check(
            len(ledgers[arm]) == STEPS
            and f["events"] == totals["target_events_per_arm"]
            and f["labelled_exposures"] == totals["cue_events_per_arm"],
            "Totals differ",
        )
    check(max_loss_difference < 2e-6, "Composite objective differs")
    return dict(
        totals=totals,
        schedule_sha256=schedule_sha,
        ordered_exposures_sha256=exposure.hexdigest(),
        unique_rehearsal_rows=len(examples_seen["rehearsal"]),
        unique_pairs_drawn=len(examples_seen["paired"]),
        max_absolute_composite_loss_roundoff=max_loss_difference,
    )


def authenticate(seal):
    check(
        hashfile(MODEL / "comparison.json") == seal, "External comparison SHA differs"
    )
    comp = getjson(MODEL / "comparison.json")
    fits = {}
    for a in ARMS:
        d = MODEL / a
        check(hashfile(d / "fit.json") == comp["fit_sha256"][a], "Changed arm receipt")
        f = getjson(d / "fit.json")
        check(
            (
                f["arm"],
                f["steps"],
                f["seed"],
                f["pins"],
                f["schedule_sha256"],
                f["initial_sha256"],
            )
            == (
                a,
                STEPS,
                SEED,
                comp["pins"],
                comp["schedule_sha256"],
                comp["initial_sha256"],
            ),
            "Unmatched terminal fit",
        )
        check(
            set(f["files"])
            == {
                "training.jsonl.gz",
                "writer.safetensors",
                "cue_words.json",
                "ink.bin.gz",
                "output.json",
                "architecture.json",
            },
            "Incomplete arm assets",
        )
        for name, h in f["files"].items():
            check(hashfile(d / name) == h, f"Changed {a} {name}")
        for name in ("architecture.json", "ink.bin.gz", "output.json"):
            check(
                hashfile(PRIMARY / name) == f["files"][name],
                f"Parent inventory drift in {name}",
            )
        fits[a] = f
    for name, h in comp["pins"].items():
        if name == "references/evidence/visual_cue_assessment/reservation.json":
            check(
                h == FROZEN_RESERVATION, "Reservation hash differs from published seal"
            )
        else:
            check(hashfile(ROOT / name) == h, f"Changed training pin {name}")
    return comp, fits


def tensor_hash(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        digest.update(encoded([name, list(tensor.shape), str(tensor.dtype)]))
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def optimizer(arm, net, ledger):
    import torch

    path = ROOT / "artifacts/visual_cue_writer" / (arm + ".pt")
    if not path.exists():
        return {"private_checkpoint_available": False}
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check(
        ck["arm"] == arm
        and ck["step"] == ck["next_schedule_index"] == len(ledger)
        and ck["records"] == ledger,
        "Terminal optimizer ledger mismatch",
    )
    check(
        tensor_hash(ck["net"]) == tensor_hash(net.state_dict()),
        "Terminal resume weights differ",
    )
    groups = ck["opt"]["param_groups"]
    check(
        len(groups) == 2
        and all(
            g["weight_decay"] == 0.01
            and g["betas"] == (0.9, 0.999)
            and g["eps"] == 1e-8
            and not g["amsgrad"]
            for g in groups
        ),
        "Unexpected AdamW groups",
    )
    check(
        [g["lr"] for g in groups] == ledger[-1]["rates"],
        "Terminal learning rates differ",
    )
    buffers = ck["opt"]["state"]
    ordered = [
        p
        for new in (False, True)
        for n, p in net.named_parameters()
        if n.startswith("cue_") == new
    ]
    ids = [i for g in groups for i in g["params"]]
    check(
        len(buffers) == len(ordered) == len(set(ids)),
        "Incomplete optimizer parameter coverage",
    )
    for i, p in zip(ids, ordered, strict=True):
        st = buffers[i]
        check(
            int(st["step"]) == STEPS
            and all(
                st[k].shape == p.shape and torch.isfinite(st[k]).all()
                for k in ("exp_avg", "exp_avg_sq")
            ),
            "Invalid Adam moment or step",
        )
    check(
        all(
            ck[s].dtype == torch.uint8 and ck[s].numel() > 0 for s in ("rng", "gpu_rng")
        ),
        "Missing RNG state",
    )
    return dict(
        private_checkpoint_available=True,
        tensors_with_both_terminal_adam_moments=len(ids),
        optimizer_steps_per_tensor=STEPS,
        rng_state_bytes={k: ck[k].numel() for k in ("rng", "gpu_rng")},
        checkpoint_sha256=hashfile(path),
    )


def replay_cli(arm, net, inv, paired, files):
    import os
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    import torch
    from ilm.visual_lm import usage_writer as motor

    replays = []
    with TemporaryDirectory() as tmp, torch.inference_mode():
        tmp = Path(tmp)
        for row in paired.rows[:2]:
            paths = {k: tmp / (k + ".png") for k in ("head", "example", "answer")}
            prefix = f"pair0/{row.side}"
            inputs = []
            for k in ("head", "example"):
                raw = png(getattr(row, k), paired.palette)
                files[f"{prefix}/{k}.png"] = raw
                paths[k].write_bytes(raw)
                with Image.open(BytesIO(raw)) as im:
                    inputs.append(inv.ids_of(data.read_strip(im)))
            trace = tmp / "trace.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_visual_cue",
                    "--model",
                    str(MODEL / arm),
                    "--head",
                    str(paths["head"]),
                    "--example",
                    str(paths["example"]),
                    "--output",
                    str(paths["answer"]),
                    "--trace",
                    str(trace),
                ],
                cwd=ROOT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                check=True,
            )
            src = torch.tensor([[motor.DEFINE, *inputs[0], motor.SEP, *inputs[1]]])
            mem, mask, logits = net.encode_with_cue(src)
            previous = [motor.BOS]
            emitted = []
            stop = "cap"
            for _ in range(192):
                pred = net.decode(mem, mask, torch.tensor([previous]))[0, -1].argmax()
                tile = int(net.surfaces[pred])
                if tile == motor.END:
                    stop = "eos"
                    break
                previous.append(tile)
                emitted.append(inv.blobs[tile - motor.OFFSET])
            output = paths["answer"].read_bytes()
            keys = tuple(sha256(tile).hexdigest() for tile in emitted)
            predicted = png(keys, dict(zip(keys, emitted, strict=True)))
            check(output == predicted, "Independent greedy PNG differs")
            status = getjson(trace)
            logits = logits[0].float()
            i = int(logits.argmax())
            check(
                (
                    status["stop"],
                    status["length"],
                    status["cue_index"],
                    tuple(status["cue_word"]),
                )
                == (stop, len(keys), i, net.cue_words[i]),
                "CLI terminal trace differs",
            )
            for k, v in (
                ("cue_logit", logits[i]),
                ("cue_probability", logits.softmax(-1)[i]),
                ("slot_weight", (2 * logits).softmax(-1)[i]),
            ):
                check(abs(status[k] - float(v)) <= 1e-5, f"Trace differs in {k}")
            files[f"{prefix}/{arm}.png"] = output
            files[f"{prefix}/{arm}.json"] = trace.read_bytes()
            replays.append(
                dict(
                    row_id=row.row_id,
                    stop=stop,
                    length=len(keys),
                    cue_index=i,
                    native_png_sha256=sha256(output).hexdigest(),
                    path=f"{prefix}/{arm}.png",
                )
            )
    return replays


def resources(comp, fits, seal):
    owner = getjson(OUT / "live_owner.json")
    journal = getjson(OUT / "service_checkpoints.json")
    pid = int(owner["properties"]["ExecMainPID"])
    check(
        owner["priority_marker_pid"] == pid
        and len(owner["lock_modes"]) == 2
        and all(v == [["ADVISORY", "WRITE"]] for v in owner["lock_modes"].values()),
        "GPU ownership",
    )
    expected = [(arm, step) for arm in ARMS for step in range(64, STEPS + 1, 64)]
    check(
        all(r["pid"] == pid for r in journal)
        and journal[-1]["message"] == "Matched terminal fits " + seal,
        "Wrong service journal",
    )
    observed = [r["message"].split() for r in journal[:-1]]
    check(
        [(a, int(n)) for a, n, _ in observed] == expected
        and all(r["unix_us"] <= s["unix_us"] for r, s in zip(journal, journal[1:])),
        "Wrong checkpoint ordering",
    )
    check(
        sum(f["seconds"] for f in fits.values()) == comp["seconds_total"] < 2700,
        "Fit exceeds registered budget",
    )
    result = {}
    for a, f in fits.items():
        cg = f["cgroup"]
        check(
            f["cpu_affinity"] == owner["affinity"]
            and len(f["cpu_affinity"]) <= 2
            and f["cpu_threads"] <= 2
            and 0
            < f["peak_gpu_allocated_bytes"]
            <= f["peak_gpu_reserved_bytes"]
            <= 22 * 2**30
            and int(cg["memory.peak"])
            <= int(cg["memory.max"])
            == int(owner["properties"]["MemoryMax"])
            and cg["path"].endswith("/" + owner["service"] + ".service")
            and cg["cpu.max"] == "200000 100000"
            and f["resumed_from"] is None
            and f["checkpoint_interval"] == 64,
            "Unmatched hardware or resume status",
        )
        result[a] = {
            k: f[k]
            for k in (
                "seconds",
                "cpu_affinity",
                "cpu_threads",
                "peak_gpu_reserved_bytes",
                "peak_gpu_allocated_bytes",
                "host_peak_rss_kib",
                "gpu",
                "cgroup",
            )
        }
    return dict(
        arms=result,
        active_seconds_total=comp["seconds_total"],
        journal_checkpoints=len(expected),
        service_checkpoints_sha256=hashfile(OUT / "service_checkpoints.json"),
        live_owner_sha256=hashfile(OUT / "live_owner.json"),
    )


def write_archive(files):
    from zipfile import ZipFile, ZipInfo

    dest = OUT / "cli.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, raw in sorted(files.items()):
            archive.writestr(ZipInfo(name), raw)
    tmp.replace(dest)
    return hashfile(dest)


def main(seal):
    import os
    import sys
    import torch
    from ilm.visual_lm import usage_writer as motor
    from ilm.visual_lm.visual_cue_writer import CueWriter

    def train_only(event, args):
        if event == "open" and isinstance(args[0], (str, os.PathLike)):
            path = Path(args[0])
            if (
                path.parent.name == "kaikki_chinese_senses"
                and path.name.startswith(("dev", "test"))
            ) or "visual_cue_assessment" in path.parts:
                raise ValueError("Prohibited assessment material in TRAIN audit")

    sys.addaudithook(train_only)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and len(os.sched_getaffinity(0)) == 1,
        "Use a single CPU with CUDA hidden",
    )
    comp, fits = authenticate(seal)
    rows, paired, broad, vocab = load_training()
    ledgers = {
        a: list(data.native.read_rows(MODEL / a / "training.jsonl.gz")) for a in ARMS
    }
    schedule = audit_steps(rows, paired, broad, vocab, ledgers, comp, fits)
    train_keys = {
        k
        for r in rows
        for fld in ("head", "example", "gloss", "translation")
        for k in r[fld] or ()
    }
    train_english = {
        k for r in rows for fld in ("gloss", "translation") for k in r[fld] or ()
    }
    inv = motor.Inventory.load(PRIMARY)
    check(
        tuple(sorted(train_keys)) == tuple(inv.ids)
        and set(inv.ids_of(train_english)) == set(inv.output),
        "TRAIN ink inventory mismatch",
    )
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    parent = CueWriter.from_parent(PRIMARY, inv, vocab)
    initial_sha = tensor_hash(parent.state_dict())
    check(
        initial_sha == comp["initial_sha256"],
        "Initial state digest mismatch: " + initial_sha,
    )
    torch.set_float32_matmul_precision("highest")
    initial = probe(parent, inv, paired, vocab)
    args = dict(
        rows=len(rows),
        broad_targets=len(broad),
        pair_sides=len(paired.rows),
        cue_words=len(vocab),
        pictured_heads=len({r.head for r in paired.rows}),
        variant_families=len({r.family for r in paired.rows}),
        distinct_pair_links=len({r.row_id for r in paired.rows}),
        all_train_shapes=len(train_keys),
        english_output_shapes=len(train_english),
    )
    files = {}
    out = {}
    for a in ARMS:
        net, inv = CueWriter.load(MODEL / a)
        check(
            net.cue_words == tuple(vocab)
            and fits[a]["parameters"] == sum(p.numel() for p in net.parameters()),
            "Terminal architecture mismatch",
        )
        final = probe(net, inv, paired, vocab)
        delta = {}
        for phase, p in (("initial", initial), ("final", final)):
            reported = fits[a]["probe_" + phase]
            delta[phase] = {
                k: p[k] - reported[k] for k in ("true_correct", "exchanged_correct")
            }
            delta[phase]["mean_definition_nats"] = (
                p["mean_definition_nats"] - reported["mean_gloss_nats"]
            )
        out[a] = dict(
            terminal_probe=final,
            cpu_minus_producer_probe=delta,
            changed_parameter_arrays=sum(
                not torch.equal(v, parent.get_parameter(n))
                for n, v in net.named_parameters()
            ),
            optimizer=optimizer(a, net, ledgers[a]),
            cli=replay_cli(a, net, inv, paired, files),
            terminal_weights_sha256=fits[a]["files"]["writer.safetensors"],
        )
    receipt = dict(
        comparison_sha256=seal,
        fit_sha256=comp["fit_sha256"],
        adapter_receipt_sha256=PAIR_SHA,
        training=args,
        schedule=schedule,
        initial_sha256=initial_sha,
        initial_probe=initial,
        arms=out,
        resource_checks=resources(comp, fits, seal),
        cli_sha256=hashfile(ROOT / "scripts/write_visual_cue.py"),
        cli_zip_sha256=write_archive(files),
        audit_sha256=hashfile(Path(__file__)),
        probe_method="CPU float32, one authentic TRAIN strip at a time, EOS and physical escape included, first 128 sealed pair sides.",
        scope="The authenticated code and ledger replay establish the declared TRAIN schedule. The reservation was checked against its externally published digest only. Historical operating-system file-access logs were not available.",
        attribution="Chinese example and definition strips are derived from English Wiktionary contributors via Kaikki.org, CC BY-SA 4.0. Original row IDs and the corresponding source edition are in the linked TRAIN releases.",
    )
    (OUT / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "initial": initial,
                "terminal": {a: out[a]["terminal_probe"] for a in ARMS},
                "receipt_sha256": hashfile(OUT / "receipt.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        required=True,
        help="Externally communicated SHA-256 of the terminal comparison",
    )
    main(parser.parse_args().seal)
