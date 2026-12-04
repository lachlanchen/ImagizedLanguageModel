"""Measure the pictured cue inventory and its source-conditioned probability mass."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp
import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import audit_visual_cue_words as trace
from scripts.write_visual_usage import native

ROOT = trace.ROOT
HOME = trace.E / "visual_cue_shortlist"
FROZEN = "a8ecde646c81e37d418b24d7214d06a307b112271809e74ec9b4368df2225eb5"
JOINED = "9848a8559dd9bd9261c433a51be32fbb54a240621e5bdcad3306b354921e9a20"
KS = (1, 8, 64)


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


@torch.inference_mode()
def emit():
    trace.verify(trace.GEN / "freeze.json", FROZEN)
    seal = trace.read(trace.GEN / "freeze.json")
    for name, sha in seal["files"].items():
        trace.verify(trace.GEN / name, sha)
    cases = trace.read(trace.GEN / "emissions.json")["cases"]
    if len(cases) != 204:
        raise ValueError("Incomplete source population")
    arrays = {}
    for arm, model in trace.MODELS.items():
        directory = ROOT / "models/visual_cue_writer" / model
        for name in (
            "fit.json",
            "writer.safetensors",
            "architecture.json",
            "output.json",
            "ink.bin.gz",
            "cue_words.json",
        ):
            p = directory / name
            trace.verify(p, seal["bindings"][str(p.relative_to(ROOT))])
        net, inv = CueWriter.load(directory)
        vals = []
        with ZipFile(trace.GEN / "pixels.zip") as images:
            for case in cases:
                h, hb = native(images.read(case["head"] + ".png"))
                if len(case["examples"]) != 2:
                    raise ValueError("Unpaired source")
                for item in case["examples"]:
                    x, xb = native(images.read(item["png"] + ".png"))
                    bank = hb | xb
                    if bank.keys() - inv.ids.keys():
                        inv.add(bank, bank)
                        net.update_ink(inv)
                    src = motor.pad([motor.source(inv.ids_of(h), inv.ids_of(x))], "cpu")
                    scores = net.cue_logits(src)[0].float().numpy()
                    idx = int(np.argmax(scores))
                    orig = item["cue_traces"][arm]
                    if (
                        scores.shape != (4500,)
                        or not np.isfinite(scores).all()
                        or idx != orig["cue_index"]
                        or tuple(orig["cue_word"]) != net.cue_words[idx]
                        or float(scores[idx]) != orig["cue_logit"]
                    ):
                        raise ValueError("Restored logits disagree with original CLI")
                    vals.append(scores.copy())
        arrays[arm] = np.stack(vals).reshape(204, 2, 4500)
    with TemporaryDirectory(dir=HOME.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez_compressed(stage / "logits.npz", **arrays)
        dump(
            stage / "freeze.json",
            dict(
                source=FROZEN,
                code_sha256=trace.hashfile(Path(__file__)),
                logits_sha256=trace.hashfile(stage / "logits.npz"),
                shape=[204, 2, 4500],
                heads=[c["id"] for c in cases],
                examples=[[q["id"] for q in c["examples"]] for c in cases],
            ),
        )
        stage.rename(HOME)


def measure(scores, slots):
    """Score both independent source images against each fixed exclusive set."""
    ranked = np.argsort(-scores, axis=-1, kind="stable")
    logp = scores.astype(np.float64) / 0.5
    logp -= logsumexp(logp, axis=-1, keepdims=True)
    rows = []
    for side, ids in enumerate(slots):
        ids = sorted(ids)
        r = dict(indices=ids)
        if ids:
            for src, label in ((side, "own"), (1 - side, "mate")):
                loc = np.flatnonzero(np.isin(ranked[src], ids))
                r[label + "_rank"] = int(loc[0]) + 1
                r[label + "_log_mass"] = float(logsumexp(logp[src, ids]))
        rows.append(r)
    return rows


def summarize(rows):
    answered = [r for row in rows for r in row if r["indices"]]
    paired = [row for row in rows if all(r["indices"] for r in row)]

    def hits(r, k, src):
        return r.get(src + "_rank", 4501) <= k

    by_k = {}
    for k in KS:
        by_k[str(k)] = {
            src: dict(
                queries=sum(hits(r, k, src) for r in answered),
                both=sum(all(hits(r, k, src) for r in row) for row in paired),
            )
            for src in ("own", "mate")
        }
    deltas = np.array(
        [
            np.mean([r["own_log_mass"] - r["mate_log_mass"] for r in row])
            for row in paired
        ]
    )
    stats = {}
    if len(deltas):
        rng = np.random.default_rng(20261204)
        means = deltas[rng.integers(len(deltas), size=(10000, len(deltas)))].mean(1)
        stats = dict(
            mean=float(deltas.mean()),
            ci95=np.quantile(means, [0.025, 0.975]).tolist(),
            positive=int((deltas > 1e-12).sum()),
            negative=int((deltas < -1e-12).sum()),
            tied=int((np.abs(deltas) <= 1e-12).sum()),
        )
    return dict(
        inventory_queries=len(answered),
        inventory_pairs=len(paired),
        by_k=by_k,
        paired_log_mass=stats,
    )


def score(freeze_sha):
    trace.verify(HOME / "freeze.json", freeze_sha)
    frozen = trace.read(HOME / "freeze.json")
    trace.verify(HOME / "logits.npz", frozen["logits_sha256"])
    trace.verify(trace.JOIN / "exact.jsonl.gz", JOINED)
    original, pixels, _ = trace.panel(trace.OLD, trace.OLD_SHA)
    with gzip.open(trace.JOIN / "exact.jsonl.gz", "rt") as f:
        attachments = [json.loads(l) for l in f]
    alpha = {k for k, v in trace.data.readings().items() if any(c.isalpha() for c in v)}
    ledger = [
        dict(id=c["id"], examples=frozen["examples"][i], arms={})
        for i, c in enumerate(original)
    ]
    result = {}
    with np.load(HOME / "logits.npz") as logits:
        for arm, model in trace.MODELS.items():
            words = trace.read(
                ROOT / "models/visual_cue_writer" / model / "cue_words.json"
            )
            vocab = {tuple(w): i for i, w in enumerate(words)}
            for i, (c, a, row) in enumerate(
                zip(original, attachments, ledger, strict=True)
            ):
                if (
                    c["id"] != a["id"]
                    or c["id"] != frozen["heads"][i]
                    or row["examples"] != [q["id"] for q in a["examples"]]
                ):
                    raise ValueError("Source/target order differs")
                sets = []
                for q in a["examples"]:
                    ink = pixels[c["candidates"][q["target"]]["png"]]
                    sets.append(
                        {vocab[w] for w in trace.words(ink, alpha)[0] if w in vocab}
                    )
                exclusive = [sets[0] - sets[1], sets[1] - sets[0]]
                row["arms"][arm] = measure(logits[arm][i], exclusive)
            result[arm] = summarize([r["arms"][arm] for r in ledger])
    genuine = result["true_cue"]
    gate = (
        genuine["by_k"]["8"]["own"]["queries"] >= 102
        and genuine["paired_log_mass"].get("ci95", [0])[0] > 0
    )
    with gzip.GzipFile(str(HOME / "rows.jsonl.gz"), "wb", mtime=0) as out:
        for r in ledger:
            out.write((json.dumps(r, separators=(",", ":")) + "\n").encode())
    dump(
        HOME / "result.json",
        dict(
            freeze=freeze_sha,
            reference_join=JOINED,
            ledger_sha256=trace.hashfile(HOME / "rows.jsonl.gz"),
            heads=len(ledger),
            queries=2 * len(ledger),
            arms=result,
            branch_gate=bool(gate),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("emit")
    s = sub.add_parser("score")
    s.add_argument("--freeze-sha256", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "emit":
        emit()
    elif (HOME / "result.json").exists():
        raise SystemExit("Score already exists")
    else:
        score(args.freeze_sha256)
