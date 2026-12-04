"""Check the two word-run fits, their native optical assignments, masks and restored CLIs."""

import argparse
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load_file
import torch

from ilm.visual_lm import word_run_translation as model
from scripts import audit_ordered_translation_training as audit
from scripts.etym import word_translation_sources as fresh
from scripts.etym import visual_translation_partition as data

check, bound, enc, H = audit.check, audit.bound, audit.compact, audit.H
ROOT = data.corpus.ROOT
MODEL = ROOT / "models/visual_word_run_translation"
ARMS = {
    "genuine": MODEL,
    "permuted": ROOT / "models/visual_word_run_translation_permuted",
}
PARENT = ROOT / "models/visual_translation_writer/genuine"
WORK = ROOT / "artifacts/visual_word_run_translation"
OUT = ROOT / "references/evidence/word_translation_training_audit"


def read(p):
    return json.loads(p.read_bytes())


def save(p, d):
    b = (json.dumps(d, indent=2, allow_nan=False) + "\n").encode()
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        check(p.read_bytes() == b, "Changed existing receipt")
    else:
        p.write_bytes(b)


def hash_tensors(state):
    h = sha256()
    for k, t in sorted(state.items()):
        h.update(enc([k, list(t.shape), str(t.dtype)]))
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def bank():
    inv = model.glyph.Inventory.load(PARENT)
    white = inv.ids[sha256(bytes(1024)).hexdigest()]
    ids, slots, weights, domains = [], [], [], []
    corpus_hash = sha256()
    lexicon = set()
    stats = {
        d: dict(rows=0, words=Counter(), gaps=Counter(), lengths=Counter(), cells=0)
        for d in ("tatoeba", "kaikki")
    }
    for row, meta in zip(
        data.train(), audit.json_rows(data.PUBLIC / "fit.ids.jsonl.gz"), strict=True
    ):
        check(
            all(
                getattr(row, k) == meta[k]
                for k in ("id", "domain", "component", "weight", "teacher_index")
            ),
            "Invalid row ordering or input metadata",
        )
        src = [inv.ids[k] for k in row.zh]
        tgt = [inv.ids[k] for k in row.en]
        terms = []
        spaces = 0
        for is_blank, group in itertools.groupby(tgt, key=lambda i: i == white):
            chars = tuple(group)
            if is_blank:
                spaces = len(chars)
            else:
                terms.append((chars, spaces))
                spaces = 0
        terms.append(((), spaces))
        check(
            [j for chars, gap in terms for j in ((white,) * gap + chars)] == tgt,
            "Bad segmentation",
        )
        if not ids:
            first = data.png(row.zh, data.palette())
        d = stats[row.domain]
        d["rows"] += 1
        d["gaps"].update(g for chars, g in terms)
        d["lengths"][len(terms) - 1] += 1
        d["words"].update(chars for chars, g in terms)
        d["cells"] += len(tgt)
        lexicon.update(chars for chars, g in terms if chars)
        corpus_hash.update(
            enc([row.id, row.domain, row.component, src, tgt, row.weight])
        )
        ids.append(row.id)
        slots.append(len(terms))
        weights.append(row.weight)
        domains.append(row.domain == "kaikki")
    runs = ((), *sorted(lexicon))
    check(len(set(ids)) == len(ids) == 59898, "Wrong FIT scope")
    cohort = dict(
        rows=len(ids),
        lexical_prototypes=len(runs) - 1,
        max_lexical_length=max(slots) - 1,
        max_white_gap=max(g for d in stats.values() for g in d["gaps"]),
        slots_per_epoch=sum(slots),
        native_roundtrips=len(ids),
        fit_surfaces_sha256=corpus_hash.hexdigest(),
        fit_order_sha256=sha256(enc(ids)).hexdigest(),
        first_id=ids[0],
    )
    counts = {
        k: dict(
            rows=v["rows"],
            word_class_occurrences=[v["words"][w] for w in runs],
            length_classes={str(t): n for t, n in v["lengths"].items()},
            gap_classes={str(t): n for t, n in v["gaps"].items()},
            native_target_cells=v["cells"],
        )
        for k, v in stats.items()
    }
    return (
        inv,
        runs,
        np.asarray(slots),
        np.asarray(weights, dtype=np.float32).astype(np.float64),
        np.asarray(domains),
        cohort,
        counts,
        first,
    )


def optical_check(inv, runs, optical):
    # Float64 reconstruction from bytes, with an explicit tolerance for fp32 pooling and products.
    tiles = {
        i: np.frombuffer(raw, np.uint8).reshape(8, 4, 8, 4).mean(axis=(1, 3)).ravel()
        / 255
        for i, raw in enumerate(inv.blobs, model.glyph.OFFSET)
    }
    keys = {
        i: sha256(raw).digest() for i, raw in enumerate(inv.blobs, model.glyph.OFFSET)
    }
    worst = 0.0
    for i, run in enumerate(runs):
        feature = np.zeros(385)
        if run:
            imgs = np.array([tiles[j] for j in run])
            weights = np.arange(1, len(run) + 1)
            feature[:256] = np.concatenate(
                [
                    imgs[0],
                    imgs[-1],
                    np.average(imgs, weights=weights[::-1], axis=0),
                    np.average(imgs, weights=weights, axis=0),
                ]
            )
            for left, right in zip(run, run[1:]):
                h = sha256(keys[left] + keys[right]).digest()
                feature[256 + h[0] % 128] += (1 if h[1] % 2 == 0 else -1) / max(
                    1, len(run) - 1
                )
            feature[-1] = math.log1p(len(run))
        worst = max(worst, float(np.abs(feature - optical[i]).max()))
    check(worst < 1e-6, "Incorrect optical spelling features")
    return worst


def run_cli(directory, first, passes):
    with TemporaryDirectory() as name:
        dest = Path(name)
        (dest / "source.png").write_bytes(first)
        command = [
            sys.executable,
            "-m",
            "scripts.write_visual_word_run_translation",
            "--source",
            str(dest / "source.png"),
            "--model",
            str(directory),
            "--passes",
            str(passes),
            "--output",
            str(dest / "answer.png"),
            "--trace",
            str(dest / "trace.json"),
        ]
        subprocess.run(command, check=True, capture_output=True)
        return (dest / "answer.png").read_bytes(), (dest / "trace.json").read_bytes()


def inspect_arm(arm, report, inv, runs, cohort, counts, first):
    directory = ARMS[arm]
    check(
        report["cohort"] == cohort
        and sha256(enc(runs)).hexdigest()
        == report["inventory_sha256"]
        == H(directory / "runs.json"),
        "Native word IDs or FIT cohort differ",
    )
    bound(directory / "ink.bin.gz", H(PARENT / "ink.bin.gz"))
    bound(directory / "output.json", H(PARENT / "output.json"))
    check(
        next(audit.json_rows(directory / "fit_inventory.json.gz")) == counts,
        "FIT class counts differ",
    )
    spec = read(directory / "architecture.json")
    check(spec["spelling_assignment"] == arm, "Wrong physical assignment")
    address = list(range(len(runs)))
    if arm == "permuted":
        cycle = address[1:]
        random.Random(20261227).shuffle(cycle)
        for i, j in zip(cycle, cycle[1:] + cycle[:1]):
            address[i] = j
    check(
        sha256(enc(address)).hexdigest() == report["donor_sha256"]
        and (arm == "genuine" or all(i != d for i, d in enumerate(address) if i)),
        "Wrong donor addresses",
    )
    torch.manual_seed(20261224)
    net = model.MaskedWriter(
        inv, runs, spec["max_words"], spec["max_gap"], assignment=arm
    )
    parent = load_file(PARENT / "writer.safetensors")
    state = net.state_dict()
    for k in state:
        if k.startswith(("emb.", "eye.", "pos.", "reader.")):
            state[k] = parent[k]
    check(
        hash_tensors(state) == report["initial_sha256"],
        "Initial trainable state differs",
    )
    feat = net.spelling.numpy()
    canonical = feat[np.argsort(address)]
    check(
        sha256(feat.tobytes()).hexdigest() == report["spelling_sha256"]
        and sha256(canonical.tobytes()).hexdigest()
        == report["canonical_spelling_sha256"],
        "Feature assignment differs",
    )
    worst = optical_check(inv, runs, canonical)
    same = int(np.all(canonical[1:] == feat[1:], axis=1).sum())
    check(same == report["non_eos_same_feature"], "Wrong coincident feature count")
    params = sum(t.numel() for t in net.parameters())
    nparams = len(list(net.parameters()))
    del parent, state, net, feat, canonical
    terminal = load_file(directory / "writer.safetensors")
    ck_path = WORK / (arm + "_optimizer.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    check(
        ck["step"] == report["steps"]
        and all(report[k] == v for k, v in ck["binding"].items()),
        "Wrong terminal checkpoint",
    )
    check(
        set(terminal) == set(ck["model"])
        and all(torch.equal(t, ck["model"][k]) for k, t in terminal.items())
        and hash_tensors(terminal) == report["terminal_sha256"],
        "Terminal state differs",
    )
    check(
        len(ck["optimizer"]["state"]) == nparams
        and all(
            s["step"].item() == report["steps"]
            for s in ck["optimizer"]["state"].values()
        ),
        "Optimizer coverage differs",
    )
    check(
        all(
            r == s
            for r, s in zip(
                ck["ledger"],
                audit.json_rows(directory / "training.jsonl.gz"),
                strict=True,
            )
        ),
        "Checkpoint ledger differs",
    )
    del terminal, ck
    hashes = report["first_fit_replay"]
    check(
        sha256(first).hexdigest() == hashes["source.png"],
        "Native first FIT input differs",
    )
    for p in (1, 4):
        png, trace = run_cli(directory, first, p)
        check(
            sha256(png).hexdigest() == hashes[f"pass{p}.png"]
            and sha256(trace).hexdigest() == hashes[f"pass{p}.json"],
            "Fresh CPU CLI differs",
        )
    check(params == report["parameters"], "Parameter count differs")
    return dict(
        assignment=arm,
        max_optical_float64_drift=worst,
        same_non_eos_feature_rows=same,
        permuted_non_eos_addresses=sum(i != j for i, j in enumerate(address)),
        initial_trainables_sha256=report["initial_sha256"],
        terminal_sha256=report["terminal_sha256"],
        optimizer_tensors=nparams,
        optimizer_checkpoint_sha256=H(ck_path),
        first_fit_cli=hashes,
        training_seconds=report["training_seconds"],
        resources={
            k: report[k]
            for k in ("threads", "cpu_affinity", "cgroup", "device", "peak_gpu_bytes")
            if k in report
        },
    )


def check_batches(reports, slots, weights, domains):
    stages = [audit.json_rows(p / "training.jsonl.gz") for p in ARMS.values()]
    schedule = []
    totals = Counter()
    n = len(slots)
    steps = 12 * math.ceil(n / 64)
    for epoch in range(12):
        order = list(range(n))
        random.Random(20261225 + epoch).shuffle(order)
        for start in range(0, n, 64):
            ids = order[start : start + 64]
            schedule.append(ids)
            step = len(schedule)
            sizes = slots[ids]
            rng = np.random.Generator(np.random.PCG64(20261226 + step))
            bits = np.zeros((len(ids), sizes.max()), bool)
            for i, size in enumerate(sizes):
                quarter = (4, 4, 4, 1, 2, 3)[rng.integers(6)]
                selected = rng.permutation(size)[: (size * quarter + 3) // 4]
                bits[i, selected] = True
            counts = [int(bits[domains[ids] == j].sum()) for j in (False, True)]
            expected = dict(
                step=step,
                epoch=epoch + 1,
                indices=ids,
                weight_sum=float(weights[ids].sum()),
                slot_count=int(sizes.sum()),
                masked_positions=sum(counts),
                masked_eos=int(bits[np.arange(len(ids)), sizes - 1].sum()),
                mask_sha256=sha256(np.packbits(bits.ravel()).tobytes()).hexdigest(),
                masked_by_domain=counts,
            )
            rate = 0.0004 * (
                step / 256
                if step <= 256
                else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 256) / (steps - 256)))
            )
            for records in stages:
                record = next(records)
                check(
                    all(record[k] == v for k, v in expected.items())
                    and math.isclose(rate, record["rate"], rel_tol=1e-14)
                    and all(
                        math.isfinite(record[k])
                        for k in (
                            "length_ce",
                            "word_ce",
                            "gap_ce",
                            "grad_norm",
                            "seconds",
                        )
                    ),
                    "Mismatch at update " + str(step),
                )
            totals.update(
                {
                    k: expected[k]
                    for k in ("slot_count", "masked_positions", "masked_eos")
                }
            )
            totals["masked_tatoeba"] += counts[0]
            totals["masked_kaikki"] += counts[1]
    check(all(next(s, None) is None for s in stages), "Extra ledger rows")
    for r in reports.values():
        check(
            len(schedule) == steps == r["steps"]
            and sha256(enc(schedule)).hexdigest() == r["schedule_sha256"],
            "Schedule differs",
        )
        check(
            r["presentations"] == r["length_decisions"] == 12 * n
            and r["epochs"] == 12
            and r["word_decisions"]
            == r["gap_decisions"]
            == r["masked_positions"]
            == totals["masked_positions"]
            and r["masked_eos"] == totals["masked_eos"]
            and r["masked_by_domain"]
            == {d: totals["masked_" + d] for d in ("tatoeba", "kaikki")},
            "Recorded aggregates differ",
        )
    return dict(
        steps_per_arm=steps,
        presentations_per_arm=12 * n,
        weight_sum_per_epoch=float(weights.sum()),
        **totals,
    )


def training(seal):
    bound(MODEL / "comparison.json", seal)
    comparison = read(MODEL / "comparison.json")
    inv, runs, slots, weights, domains, cohort, counts, first = bank()
    reports = {}
    result = {}
    for arm, d in ARMS.items():
        bound(d / "fit.json", comparison["fit_sha256"][arm])
        r = read(d / "fit.json")
        for name, h in r["files"].items():
            bound(d / name, h)
        for name, h in r["pins"].items():
            bound(ROOT / name, h)
        reports[arm] = r
        result[arm] = inspect_arm(arm, r, inv, runs, cohort, counts, first)
    check(
        reports["genuine"]["initial_sha256"] == reports["permuted"]["initial_sha256"]
        and reports["genuine"]["canonical_spelling_sha256"]
        == reports["permuted"]["canonical_spelling_sha256"],
        "Inconsistent matched comparator",
    )
    payload = dict(
        comparison_sha256=seal,
        implementation_sha256=H(Path(__file__)),
        cohort=cohort,
        batches=check_batches(reports, slots, weights, domains),
        arms=result,
    )
    save(OUT / "training.json", payload)
    print(H(OUT / "training.json"), flush=True)


def external(seal, comparison):
    bound(MODEL / "comparison.json", comparison)
    root = ROOT / "references/evidence/visual_word_translation"
    bound(root / "freeze.json", seal)
    freeze = read(root / "freeze.json")
    for name in ("emissions.json", "pixels.zip"):
        bound(root / name, freeze["files"][name])
    fits = read(MODEL / "comparison.json")["fit_sha256"]
    for arm, d in ARMS.items():
        bound(d / "fit.json", fits[arm])
        check(fits[arm] in freeze["bindings"].values(), "Wrong released model")
    src = next(fresh.inputs())
    row = read(root / "emissions.json")["cases"][0]
    check(row["id"] == src.id, "Wrong first source")
    items = {}
    with ZipFile(root / "pixels.zip") as z:
        check(src.png == z.read(row["source"] + ".png"), "Changed release input")
        for arm, name, passes in (
            ("genuine", "four_step", 4),
            ("genuine", "one_step", 1),
            ("permuted", "permuted_ink", 4),
        ):
            raw, t = run_cli(ARMS[arm], src.png, passes)
            a = dict(row["arms"][name])
            h = a.pop("png")
            check(
                raw == z.read(h + ".png")
                and sha256(raw).hexdigest() == h
                and json.loads(t) == a,
                "External replay differs for " + name,
            )
            items[name] = dict(
                png=h,
                trace_sha256=sha256(t).hexdigest(),
                passes=passes,
                stop=a["stop"],
                length=a["length"],
                trace_steps=len(a["trace"]),
            )
    save(
        OUT / "external.json",
        dict(
            freeze_sha256=seal,
            comparison_sha256=comparison,
            id=src.id,
            source_png=row["source"],
            arms=items,
            implementation_sha256=H(Path(__file__)),
        ),
    )
    print(H(OUT / "external.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison-sha256", required=True)
    p.add_argument("--external-sha256")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.external_sha256:
        external(a.external_sha256, a.comparison_sha256)
    else:
        training(a.comparison_sha256)
