"""Fit a visual Xu radical estimator on the authenticated CODH FIT images."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from ilm.seal_gloss import canonical, optical
from ilm import seal_radical_posterior as eye
from scripts.etym import shuowen_codh_source as source


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"
PANEL = ROOT / "references/evidence/seal_radical_assessment/reservation.json"
FIT_PIN = "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3"
PANEL_PIN = "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98"
TEMPERATURES = [1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
FRACTIONS = [0, 0.25, 0.5, 0.75, 1]


def ridge(features, y, k):
    counts = np.bincount(y, minlength=k)
    mu = features.mean(axis=0)
    x = features - mu
    gram = x.T @ x
    gram.flat[:: gram.shape[0] + 1] += 1
    targets = np.eye(k)[y] - counts / len(y)
    coef = np.linalg.solve(gram, x.T @ targets)
    return coef, -mu @ coef, (counts + 0.5) / (len(y) + 0.5 * k)


def loss(probs, labels):
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))


def calibrate(rows, labels, features, bank, hashes):
    held = np.array(
        [
            int(
                sha256(("seal-radical-cal-v1|" + r["family"]).encode()).hexdigest()[:8],
                16,
            )
            % 5
            == 0
            for r in rows
        ]
    )
    classes, inner = np.unique(labels[~held], return_inverse=True)
    index = {r: i for i, r in enumerate(classes)}
    gold = np.array([index.get(r, -1) for r in labels[held]])
    valid = gold >= 0
    coef, bias, prior = ridge(features[~held], inner, len(classes))
    residual = features[held] @ coef + bias
    sim = bank[held] @ bank[~held].T
    train_hash = hashes[~held]
    neighbor_probs = []
    for values, address in zip(sim, hashes[held]):
        order, weights = eye.neighbors(values, train_hash, address)
        neighbor_probs.append(
            np.bincount(inner[order], weights, minlength=len(classes))
            if len(order)
            else prior
        )
    neighbor_probs = np.stack(neighbor_probs)
    grid = []
    for t in TEMPERATURES:
        for f in FRACTIONS:
            probs = eye.radical_distribution(residual, prior, neighbor_probs, t, f)
            grid.append((loss(probs[valid], gold[valid]), t, f))
    nll, temperature, fraction = min(grid)
    picked = eye.radical_distribution(
        residual, prior, neighbor_probs, temperature, fraction
    )
    ranked = np.argsort(-picked, axis=1, kind="stable")
    return dict(
        temperature=temperature,
        fraction=fraction,
        nll=nll,
        grid=[dict(temperature=t, fraction=f, nll=n) for n, t, f in grid],
        train=int((~held).sum()),
        calibration=int(held.sum()),
        represented=int(valid.sum()),
        absent=int((~valid).sum()),
        absent_radicals=sorted(set(labels[held][~valid])),
        train_families=len({r["family"] for r, h in zip(rows, held) if not h}),
        calibration_families=len({r["family"] for r, h in zip(rows, held) if h}),
        classes=len(classes),
        prior_nll=float(-np.mean(np.log(prior[gold[valid]]))),
        best_classifier_nll=min(n for n, t, f in grid if f == 0),
        neighbors_nll=next(n for n, t, f in grid if f == 1),
        top_one=int(sum(ranked[:, 0] == gold)),
        top_five=int(np.any(ranked[:, :5] == gold[:, None], axis=1).sum()),
    )


def encode_rows(rows):
    fixed, learned = [], []
    encoder = eye.load_encoder()
    source.checked_file(source.ARCHIVE, source.ZIP_SHA)
    with ZipFile(source.ARCHIVE) as archive:
        for r in rows:
            raw = archive.read(r["member"])
            mask = canonical(raw)
            if (
                sha256(raw).hexdigest() != r["source"]
                or sha256(mask.tobytes()).hexdigest() != r["canonical_sha256"]
                or not mask.any()
            ):
                raise ValueError(f"Invalid FIT source {r['id']}")
            fixed.append(optical(mask))
            learned.append(encoder(mask))
    return np.stack(fixed), np.stack(learned)


def main():
    import sys

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=eye.MODELS / "seal_radical_eye")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("Use a new release directory")
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    affinity = sorted(os.sched_getaffinity(0))
    if (
        len(affinity) != 1
        or int((cg / "memory.max").read_text()) > 2 * 1024**3
        or (cg / "memory.swap.max").read_text().strip() != "0"
        or "torch" in sys.modules
    ):
        raise ValueError("Expected a single CPU/2 GiB/zero swap NumPy fit")
    start, cpu = perf_counter(), process_time()
    source.checked_file(DATA, FIT_PIN)
    source.checked_file(PANEL, PANEL_PIN)
    paths = [
        DATA,
        PANEL,
        eye.SHARED_ENCODER,
        ROOT / "ilm/seal_gloss.py",
        ROOT / "ilm/seal_gloss_numpy.py",
        ROOT / "ilm/seal_radical_posterior.py",
        Path(__file__).resolve(),
        ROOT / "references/seal_radical_eye_protocol.md",
        ROOT / "references/seal_radical_writer_protocol.md",
    ]
    with gzip.open(DATA) as f:
        rows = [
            {
                k: r[k]
                for k in (
                    "id",
                    "member",
                    "split",
                    "family",
                    "source",
                    "canonical_sha256",
                    "radical",
                )
            }
            for r in map(json.loads, f)
        ]
    if (
        len(rows) != 5626
        or len({r["id"] for r in rows}) != len(rows)
        or not all(
            r["split"] == "fit" and isinstance(r["radical"], str) and r["radical"]
            for r in rows
        )
    ):
        raise ValueError("Incomplete FIT admission or radical")
    labels = np.array([r["radical"] for r in rows])
    hashes = np.array([r["canonical_sha256"] for r in rows])
    fixed, learned = encode_rows(rows)
    bank = eye.optical_features(fixed)
    features = eye.classifier_features(learned, bank)
    calibration = calibrate(rows, labels, features, bank, hashes)
    classes, y = np.unique(labels, return_inverse=True)
    coefficients, bias, prior = ridge(features, y, len(classes))
    info = dict(
        ids=[r["id"] for r in rows],
        canonical=hashes.tolist(),
        radicals=classes.tolist(),
        temperature=calibration["temperature"],
        fraction=calibration["fraction"],
    )
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        dest = Path(tmp) / "release"
        dest.mkdir()
        geometry = dest / "geometry.json.gz"
        geometry.write_bytes(
            gzip.compress(
                json.dumps(info, ensure_ascii=False, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
        np.savez_compressed(
            dest / "classifier.npz",
            fixed=fixed,
            labels=y.astype(np.int32),
            coefficients=coefficients,
            bias=bias,
            prior=prior,
        )
        states = {p.name: source.file_hash(p) for p in dest.iterdir()}
        receipt = dict(
            files=states,
            bindings={str(p.relative_to(ROOT)): source.file_hash(p) for p in paths},
            source_zip_sha256=source.ZIP_SHA,
            shared_encoder_sha256=eye.ENCODER_SHA,
            calibration=calibration,
            rows=len(rows),
            families=len({r["family"] for r in rows}),
            radicals=len(classes),
            singletons=int(sum(n == 1 for n in Counter(labels).values())),
            min_prior=float(min(prior)),
            feature_width=features.shape[1],
            affinity=affinity,
            memory_max=int((cg / "memory.max").read_text()),
            swap_max=0,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=perf_counter() - start,
            cpu_seconds=process_time() - cpu,
        )
        (dest / "fit.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        dest.rename(a.output)
    print(source.file_hash(a.output / "fit.json"))


if __name__ == "__main__":
    main()
