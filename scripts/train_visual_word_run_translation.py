"""Train a single masked English word-image translator on the isolated bilingual FIT pack."""

import argparse
from collections import Counter
import fcntl
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from ilm.visual_lm import word_run_translation as word
from scripts.etym import visual_translation_partition as split
from scripts.train_visual_block_translation import checkpoint, write_json
from scripts.train_visual_cue_writer import (
    encode,
    resource_group,
    signal_flag,
    state_hash,
)
from scripts.train_visual_translation_writer import gpu_claim
from scripts.write_visual_usage import ROOT

MODEL = ROOT / "models/visual_word_run_translation"
WORK = ROOT / "artifacts/visual_word_run_translation"
PARENT = ROOT / "models/visual_translation_writer/genuine"
E = ROOT / "references/evidence"
EPOCHS, BATCH = 12, 64
H = split.H


def read(path):
    return json.loads(path.read_bytes())


def bindings(source_sha, panel_sha):
    pins = {}

    def bind(path, expected=None):
        h = H(path)
        if expected is not None and h != expected:
            raise ValueError("Invalid binding: " + str(path))
        pins[str(path.relative_to(ROOT))] = h

    bind(
        ROOT / "references/visual_word_run_translation_protocol.md",
        "131bdf37401ba49457adf935e5a284640f719c0e9fb83ddad0db11e99e066587",
    )
    bind(
        ROOT / "references/visual_word_translation_assessment_protocol.md",
        "18462a2329b22f7711c3a718400ed4ef63814dca7b129a1f641bfd814d6095fb",
    )
    bind(
        ROOT / "references/word_translation_sources_protocol.md",
        "130d95c91ca449c5ee908fce6de72bf8be25dbf8dc8cef1c8c68225280691d25",
    )
    bind(
        ROOT / "references/visual_word_run_spelling_control_protocol.md",
        "dccc784d23bbc62f197f568a366f1eb3663e8132cabee04173f6b86e8d90f0ef",
    )
    bind(E / "word_translation_sources/preparation.json", source_sha)
    bind(E / "visual_word_translation_assessment/reservation.json", panel_sha)
    bind(
        split.RECEIPT,
        "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0",
    )
    part = read(split.RECEIPT)
    bind(Path(split.__file__), part["api_sha256"])
    bind(split.PUBLIC / "fit.ids.jsonl.gz", part["files"]["fit.ids.jsonl.gz"])
    bind(
        PARENT / "fit.json",
        "1f1b6c604c2eef758a2fd13be566c0284c3d84c9decbb0f0a41ae4308fd80215",
    )
    for name in (
        "writer.safetensors",
        "ink.bin.gz",
        "output.json",
        "architecture.json",
    ):
        bind(PARENT / name, read(PARENT / "fit.json")["files"][name])
    for f in (
        Path(__file__),
        Path(word.__file__),
        Path(word.glyph.__file__),
        ROOT / "ilm/visual_lm/translation_writer.py",
        ROOT / "scripts/write_visual_usage.py",
        ROOT / "scripts/write_visual_word_run_translation.py",
        ROOT / "scripts/train_visual_block_translation.py",
        ROOT / "scripts/train_visual_cue_writer.py",
        ROOT / "scripts/train_visual_translation_writer.py",
    ):
        bind(f.resolve())
    return pins


class Bank:
    def __init__(self, device):
        self.inv = word.glyph.Inventory.load(PARENT)
        white = self.inv.ids[word.WHITE]
        lexical = set()
        src = []
        pairs = []
        weights = []
        names = []
        ids = []
        corpus_hash = sha256()
        for r in split.train():
            s = self.inv.ids_of(r.zh)
            seq = self.inv.ids_of(r.en)
            parts = word.segment(seq, white)
            recovered = tuple(i for w, g in parts for i in (white,) * g + w)
            if (
                recovered != seq
                or len(seq) > word.LIMIT
                or not 0 < len(s) <= word.CONFIG.max_len
            ):
                raise ValueError("Incomplete native FIT targets or inputs")
            lexical.update(w for w, g in parts if w)
            src.append(s)
            pairs.append(parts)
            weights.append(r.weight)
            names.append(r.domain)
            ids.append(r.id)
            corpus_hash.update(encode([r.id, r.domain, r.component, s, seq, r.weight]))
        self.n = len(src)
        if (
            Counter(names) != {"kaikki": 28717, "tatoeba": 31181}
            or len(set(ids)) != self.n
        ):
            raise ValueError("FIT domain or identifier coverage differs")
        # The source inventory is itself in tile SHA order; check before sorting runs numerically.
        if list(self.inv.ids) != sorted(self.inv.ids):
            raise ValueError("Expected native tile bank sorted by SHA")
        self.runs = ((), *sorted(lexical))
        index = {w: i for i, w in enumerate(self.runs)}
        self.slots = np.array([len(ps) for ps in pairs], np.int32)
        self.src_len = np.array(list(map(len, src)), np.int32)
        self.max_words = int(self.slots.max()) - 1
        self.max_gap = max(g for ps in pairs for w, g in ps)
        a = np.zeros((self.n, self.src_len.max()), np.int32)
        w = np.zeros((self.n, self.max_words + 1), np.int32)
        g = np.zeros_like(w)
        self.names = np.array(
            [0 if name == "tatoeba" else 1 for name in names], np.int8
        )
        totals = {}
        for name in ("tatoeba", "kaikki"):
            totals[name] = dict(
                rows=0,
                word_class_occurrences=np.zeros(len(index), np.int64),
                length_classes=Counter(),
                gap_classes=Counter(),
                native_target_cells=0,
            )
        for i, (s, ps, name) in enumerate(zip(src, pairs, names)):
            a[i, : len(s)] = s
            wd = [index[z] for z, ng in ps]
            gs = [ng for z, ng in ps]
            w[i, : len(ps)], g[i, : len(ps)] = wd, gs
            d = totals[name]
            d["rows"] += 1
            d["length_classes"][len(ps) - 1] += 1
            d["gap_classes"].update(gs)
            np.add.at(d["word_class_occurrences"], wd, 1)
            d["native_target_cells"] += sum(ng + len(z) for z, ng in ps)
        for d in totals.values():
            d["word_class_occurrences"] = d["word_class_occurrences"].tolist()
        self.inventory_info = totals
        self.info = dict(
            rows=self.n,
            lexical_prototypes=len(index) - 1,
            max_lexical_length=self.max_words,
            max_white_gap=self.max_gap,
            slots_per_epoch=int(self.slots.sum()),
            native_roundtrips=self.n,
            fit_surfaces_sha256=corpus_hash.hexdigest(),
            fit_order_sha256=sha256(encode(ids)).hexdigest(),
            first_id=ids[0],
        )
        self.first = word.png(
            word.glyph.image_from_ink(
                [self.inv.blobs[i - word.glyph.OFFSET] for i in src[0]]
            )
        )
        self.src, self.words, self.gaps = [
            torch.from_numpy(x).to(device) for x in (a, w, g)
        ]
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)

    def batch(self, ids):
        return (
            self.src[ids, : self.src_len[ids].max()].long(),
            self.words[ids, : self.slots[ids].max()].long(),
            self.gaps[ids, : self.slots[ids].max()].long(),
            self.weights[ids],
        )


def schedule(n):
    rows = []
    for e in range(EPOCHS):
        ix = list(range(n))
        random.Random(20261225 + e).shuffle(ix)
        rows.extend(ix[i : i + BATCH] for i in range(0, n, BATCH))
    return rows


def masks(sizes, step):
    rng = np.random.default_rng(20261226 + step)
    mask = np.zeros((len(sizes), max(sizes)), bool)
    for j, n in enumerate(sizes):
        frac = rng.choice([1.0, 1.0, 1.0, 0.25, 0.5, 0.75])
        pos = rng.permutation(n)[: math.ceil(n * frac)]
        mask[j, pos] = True
    return mask


def losses(model, src, words, gaps, mask, valid, weights):
    state = model.source_state(src)
    length = valid.sum(-1) - 1
    proto = model.prototypes()
    h = model.slots(state, words, gaps, mask, valid, proto)
    wl, gl = model.heads(h[mask], proto)
    # A row supplies one length decision and its own mean masked word and gap CE.
    # Reweighting masked positions directly keeps the wide word logits sparse in position.
    w = weights / weights.sum()
    event_weights = (w / mask.sum(-1))[:, None].expand_as(mask)[mask]
    terms = torch.stack(
        [
            (F.cross_entropy(state[2].float(), length, reduction="none") * w).sum(),
            (
                F.cross_entropy(wl.float(), words[mask], reduction="none")
                * event_weights
            ).sum(),
            (
                F.cross_entropy(gl.float(), gaps[mask], reduction="none")
                * event_weights
            ).sum(),
        ]
    )
    return terms.sum(), terms


def fit(bank, pins, stop, prep, arm):
    torch.manual_seed(20261224)
    model = word.MaskedWriter(
        bank.inv, bank.runs, bank.max_words, bank.max_gap, assignment=arm
    )
    address = word.donors(len(bank.runs), arm)
    feat = model.spelling.numpy()
    inverse = np.argsort(address)
    feature_binding = dict(
        arm=arm,
        donor_sha256=sha256(encode(address)).hexdigest(),
        spelling_sha256=sha256(feat.tobytes()).hexdigest(),
        canonical_spelling_sha256=sha256(feat[inverse].tobytes()).hexdigest(),
        non_eos_same_feature=int(np.all(feat[1:] == feat[inverse[1:]], axis=1).sum()),
    )
    del feat
    state = model.state_dict()
    parent = load_file(str(PARENT / "writer.safetensors"))
    for k in state:
        if k.startswith(("emb.", "eye.", "pos.", "reader.")):
            state[k] = parent[k]
    model.load_state_dict(state)
    del state, parent
    model.cuda().train()
    batches = schedule(bank.n)
    initial = state_hash(model)
    binding = dict(
        **feature_binding,
        pins=pins,
        initial_sha256=initial,
        schedule_sha256=sha256(encode(batches)).hexdigest(),
        inventory_sha256=sha256(encode(bank.runs)).hexdigest(),
    )
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.01, fused=True)
    path = WORK / (arm + "_optimizer.pt")
    ledger = []
    prior_seconds = 0.0
    peak = [0, 0]
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["binding"] != binding or ck["step"] != len(ck["ledger"]):
            raise ValueError("Checkpoint belongs to another fit")
        ledger = ck["ledger"]
        if [r["indices"] for r in ledger] != batches[: len(ledger)]:
            raise ValueError("Checkpoint schedule differs")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        prior_seconds = ck["seconds"]
        peak = ck["peak"]
        del ck
    resumed = len(ledger)
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i in range(resumed, len(batches)):
        step = i + 1
        ids = batches[i]
        sizes = bank.slots[ids]
        domain = bank.names[ids]
        arr = masks(sizes, step)
        flags = torch.as_tensor(arr, device="cuda")
        valid = torch.as_tensor(np.arange(arr.shape[1]) < sizes[:, None], device="cuda")
        src, ws, gs, weights = bank.batch(ids)
        frac = (
            step / 256
            if step <= 256
            else 0.1
            + 0.45 * (1 + math.cos(math.pi * (step - 256) / (len(batches) - 256)))
        )
        rate = 0.0004 * frac
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, terms = losses(model, src, ws, gs, flags, valid, weights)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        lc, wc, gc = terms.detach().tolist()
        elapsed = prior_seconds + monotonic() - start
        ledger.append(
            dict(
                step=step,
                epoch=i // math.ceil(bank.n / BATCH) + 1,
                indices=ids,
                rate=rate,
                length_ce=lc,
                word_ce=wc,
                gap_ce=gc,
                grad_norm=float(norm),
                seconds=elapsed,
                weight_sum=float(weights.double().sum()),
                slot_count=int(sizes.sum()),
                masked_positions=int(arr.sum()),
                masked_eos=int(arr[np.arange(len(ids)), sizes - 1].sum()),
                mask_sha256=sha256(
                    np.packbits(arr, bitorder="big").tobytes()
                ).hexdigest(),
                masked_by_domain=[int(arr[domain == k].sum()) for k in (0, 1)],
            )
        )
        timeout = prep + elapsed >= 2680
        if step % 128 == 0 or step == len(batches) or stop or timeout:
            peak = [
                max(peak[0], torch.cuda.max_memory_allocated()),
                max(peak[1], torch.cuda.max_memory_reserved()),
            ]
            checkpoint(
                path,
                dict(
                    step=step,
                    seconds=elapsed,
                    binding=binding,
                    peak=peak,
                    ledger=ledger,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
            )
            print(arm, step, len(batches), round(elapsed, 1), flush=True)
        if stop or timeout:
            raise SystemExit("Resumable checkpoint retained at interruption or budget")
    if len(opt.state) != len(list(model.parameters())) or any(
        s["step"].item() != len(batches) for s in opt.state.values()
    ):
        raise ValueError("Incomplete terminal optimizer state")
    for e in range(1, EPOCHS + 1):
        if sorted(j for r in ledger if r["epoch"] == e for j in r["indices"]) != list(
            range(bank.n)
        ):
            raise ValueError("Incomplete epoch")
    m = sum(r["masked_positions"] for r in ledger)
    report = dict(
        **binding,
        terminal_sha256=state_hash(model),
        parameters=sum(p.numel() for p in model.parameters()),
        cohort=bank.info,
        presentations=EPOCHS * bank.n,
        epochs=EPOCHS,
        steps=len(batches),
        masked_positions=m,
        word_decisions=m,
        gap_decisions=m,
        length_decisions=EPOCHS * bank.n,
        masked_eos=sum(r["masked_eos"] for r in ledger),
        masked_by_domain={
            name: sum(r["masked_by_domain"][k] for r in ledger)
            for k, name in enumerate(("tatoeba", "kaikki"))
        },
        restored_source_modules=["emb", "eye", "pos", "reader"],
        resumed_from=resumed,
        training_seconds=prior_seconds + monotonic() - start,
        preparation_seconds=prep,
        peak_gpu_bytes=dict(allocated=peak[0], reserved=peak[1]),
        device=torch.cuda.get_device_name(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        threads=torch.get_num_threads(),
        cgroup=resource_group(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_version=torch.__version__,
    )
    return model, report, ledger


def publish_state(dest, bank, net, report, ledger):
    with TemporaryDirectory(dir=dest) as scratch:
        temp = Path(scratch)
        bank.inv.save(temp)
        write_json(
            temp / "architecture.json",
            word.architecture(bank.max_words, bank.max_gap, assignment=report["arm"]),
        )
        (temp / "runs.json").write_bytes(encode(bank.runs))
        save_file(
            {k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()},
            str(temp / "writer.safetensors"),
        )
        for name, rows in (
            ("training.jsonl.gz", ledger),
            ("fit_inventory.json.gz", [bank.inventory_info]),
        ):
            with gzip.GzipFile(str(temp / name), "wb", mtime=0) as f:
                for r in rows:
                    f.write(encode(r))
        report["files"] = {p.name: H(p) for p in temp.iterdir()}
        for p in temp.iterdir():
            p.replace(dest / p.name)


def replay(directory, raw):
    torch.set_num_threads(1)
    rt = word.WordRunTranslator.load(directory)
    dest = directory / "fit_replay"
    dest.mkdir(exist_ok=True)
    (dest / "source.png").write_bytes(raw)
    for passes in (1, 4):
        result = rt.generate(raw, passes=passes)
        answer = dest / f"pass{passes}.png"
        trace = dest / f"pass{passes}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_visual_word_run_translation",
                "--model",
                str(directory),
                "--source",
                str(dest / "source.png"),
                "--output",
                str(answer),
                "--trace",
                str(trace),
                "--passes",
                str(passes),
            ],
            check=True,
        )
        if result.pop("png") != answer.read_bytes() or result != read(trace):
            raise ValueError("Fresh CPU CLI differs")
    return {p.name: H(p) for p in sorted(dest.iterdir())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    MODEL.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner, signal_flag() as stop:
        fcntl.flock(owner, fcntl.LOCK_NB | fcntl.LOCK_EX)
        start = monotonic()
        pins = bindings(args.source_sha256, args.reservation_sha256)
        control = MODEL.with_name(MODEL.name + "_permuted")
        control.mkdir(exist_ok=True)
        reports = []
        with gpu_claim():
            bank = Bank("cuda")
            for arm, dest in (("genuine", MODEL), ("permuted", control)):
                receipt = dest / "fit.json"
                if receipt.exists():
                    rp = read(receipt)
                    if (
                        rp["pins"] != pins
                        or rp["arm"] != arm
                        or any(H(dest / k) != h for k, h in rp["files"].items())
                    ):
                        raise ValueError("Incompatible existing terminal arm")
                else:
                    if stop:
                        raise SystemExit("Interrupted before next arm")
                    torch.set_num_threads(2)
                    arm_start = monotonic()
                    net, rp, ledger = fit(bank, pins, stop, monotonic() - start, arm)
                    publish_state(dest, bank, net, rp, ledger)
                    del net, ledger
                    torch.cuda.empty_cache()
                    rp["first_fit_replay"] = replay(dest, bank.first)
                    rp["arm_this_invocation_wall_seconds"] = monotonic() - arm_start
                    write_json(receipt, rp)
                    print("Terminal", arm, H(receipt), flush=True)
                reports.append(rp)
        genuine, permuted = reports
        matched = (
            "pins",
            "initial_sha256",
            "schedule_sha256",
            "inventory_sha256",
            "canonical_spelling_sha256",
            "cohort",
            "parameters",
            "epochs",
            "steps",
            "presentations",
            "masked_positions",
            "word_decisions",
            "gap_decisions",
            "length_decisions",
            "masked_eos",
            "masked_by_domain",
        )
        if (
            any(genuine[k] != permuted[k] for k in matched)
            or genuine["spelling_sha256"] == permuted["spelling_sha256"]
        ):
            raise ValueError(
                "Arms differ on a matched property or use identical spelling matrices"
            )
        paired_steps = 0
        with gzip.open(MODEL / "training.jsonl.gz", "rt") as a, gzip.open(
            control / "training.jsonl.gz", "rt"
        ) as b:
            for x, y in zip(a, b, strict=True):
                left, right = json.loads(x), json.loads(y)
                keys = (
                    "step",
                    "epoch",
                    "indices",
                    "rate",
                    "weight_sum",
                    "slot_count",
                    "masked_positions",
                    "masked_eos",
                    "mask_sha256",
                    "masked_by_domain",
                )
                if any(left[k] != right[k] for k in keys):
                    raise ValueError("Unmatched step")
                paired_steps += 1
        if paired_steps != genuine["steps"]:
            raise ValueError("Incomplete matched ledger")
        comparison = dict(
            pins=pins,
            paired_steps=paired_steps,
            initial_sha256=genuine["initial_sha256"],
            fit_sha256={
                rp["arm"]: H(dest / "fit.json")
                for rp, dest in zip(reports, (MODEL, control))
            },
            weights_sha256={
                rp["arm"]: rp["files"]["writer.safetensors"] for rp in reports
            },
            seconds_training=sum(rp["training_seconds"] for rp in reports),
            feature_sha256={rp["arm"]: rp["spelling_sha256"] for rp in reports},
            permuted_equal_non_eos_features=permuted["non_eos_same_feature"],
            canonical_spelling_sha256=genuine["canonical_spelling_sha256"],
        )
        result = MODEL / "comparison.json"
        if result.exists() and read(result) != comparison:
            raise ValueError("Conflicting terminal comparison")
        write_json(result, comparison)
        print("Verified matched comparison", H(result), flush=True)


if __name__ == "__main__":
    main()
