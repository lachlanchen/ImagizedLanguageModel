"""Check the fitted radical classifier, source bank and first 32 witness distributions."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from ilm.seal_gloss import canonical, optical
from ilm.seal_radical_posterior import Eye
from scripts.etym import shuowen_codh_source as codh


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/seal_radical_eye"
FIT = "6d037d778d930a43c09f139e6cb4532f5efbc29110ff869eae7ff365058ef699"
ROSTER = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def main():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    check(
        len(os.sched_getaffinity(0)) == 1
        and int((cg / "memory.max").read_text()) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "Expected pinned CPU, 2GiB, zero swap",
    )
    start = perf_counter()
    codh.checked_file(MODEL / "fit.json", FIT)
    fit = json.loads((MODEL / "fit.json").read_bytes())
    for path, pin in fit["bindings"].items():
        codh.checked_file(ROOT / path, pin)
    codh.checked_file(codh.ARCHIVE, fit["source_zip_sha256"])
    with gzip.open(ROSTER) as f:
        rows = list(map(json.loads, f))
    eye = Eye.load(MODEL)
    with np.load(MODEL / "classifier.npz", allow_pickle=False) as state:
        fixed_bank = state["fixed"]
    labels = [r["radical"] for r in rows]
    categories = sorted(set(labels))
    check(
        list(eye.ids) == [r["id"] for r in rows]
        and list(eye.radicals) == categories
        and list(eye.hashes) == [r["canonical_sha256"] for r in rows]
        and labels == [categories[i] for i in eye.labels],
        "Different FIT roster/labels",
    )
    counts = Counter(labels)
    prior = np.array(
        [(counts[c] + 0.5) / (len(rows) + 0.5 * len(categories)) for c in categories]
    )
    check(np.array_equal(eye.prior, prior), "Prior mismatch")
    calibration = fit["calibration"]
    calibration_rows = [
        r
        for r in rows
        if int(
            sha256(("seal-radical-cal-v1|" + r["family"]).encode()).hexdigest()[:8], 16
        )
        % 5
        == 0
    ]
    inner = set(eye.ids) - {r["id"] for r in calibration_rows}
    inner_classes = {r["radical"] for r in rows if r["id"] in inner}
    check(
        (len(calibration_rows), len(inner), len(inner_classes))
        == (calibration["calibration"], calibration["train"], calibration["classes"])
        and sum(r["radical"] not in inner_classes for r in calibration_rows)
        == calibration["absent"],
        "Calibration class coverage mismatch",
    )
    grid = sorted(
        (r["nll"], r["temperature"], r["fraction"]) for r in calibration["grid"]
    )
    check(
        len(grid) == 35
        and grid[0] == (calibration["nll"], eye.temperature, eye.fraction),
        "Selected calibration differs",
    )
    heads = []
    learned = np.empty((len(rows), 96))
    with ZipFile(codh.ARCHIVE) as archive:
        for i, row in enumerate(rows):
            raw = archive.read(row["member"])
            mask = canonical(raw)
            check(
                row["split"] == "fit"
                and sha256(raw).hexdigest() == row["source"]
                and sha256(mask.tobytes()).hexdigest() == eye.hashes[i],
                "Wrong source pixels",
            )
            check(
                np.array_equal(optical(mask), fixed_bank[i]),
                "Wrong stored optical descriptor",
            )
            learned[i] = eye.encoder(mask)
            if i < 32:
                heads.append(raw)
    whole = fixed_bank.astype(np.float64)
    maps = whole.reshape(-1, 9, 6, 6)
    regions = []
    for half in (
        maps[:, :, :, :3],
        maps[:, :, :, 3:],
        maps[:, :, :3, :],
        maps[:, :, 3:, :],
    ):
        flat = half.reshape(len(rows), -1)
        norms = np.sqrt(np.sum(flat * flat, axis=1))
        regions.append(flat / np.where(norms > 0, norms, 1)[:, None])
    x = np.concatenate(
        [learned * 0.5, whole * 0.5, *[r * np.sqrt(0.125) for r in regions]], axis=1
    )
    mu = x.mean(axis=0)
    y = np.eye(len(categories))[eye.labels]
    predicted = x @ eye.coefficients + eye.bias
    err = (x - mu).T @ (predicted - (y - y.mean(axis=0))) + eye.coefficients
    residual = float(np.abs(err).max())
    bias_error = float(np.max(abs(eye.bias + mu @ eye.coefficients)))
    check(
        residual < 1e-8 and bias_error < 1e-10,
        "Restored ridge fails its normal equations",
    )
    checks = []
    for i, raw in enumerate(heads):
        scores = 0.5 * (whole @ whole[i])
        for region in regions:
            scores += 0.125 * (region @ region[i])
        order = sorted(
            (k for k in range(len(rows)) if eye.hashes[k] != eye.hashes[i]),
            key=lambda k: (-scores[k], k),
        )[:32]
        w = np.exp(16 * (scores[order] - scores[order[0]]))
        w /= sum(w)
        q = np.zeros(len(categories))
        np.add.at(q, eye.labels[order], w)
        v = np.log(prior) + predicted[i] / eye.temperature
        p = np.exp(v - v.max())
        p /= p.sum()
        expected = (
            (1 - eye.fraction) * p + eye.fraction * q
        ) * 1023 / 1024 + prior / 1024
        answer = eye.predict(raw)
        check(
            answer["nearest_id"] == eye.ids[order[0]]
            and [r["id"] for r in answer["neighbors"]] == [eye.ids[k] for k in order],
            "Independent neighbour order differs",
        )
        returned = np.array([answer["radicals"][c] for c in categories])
        prob_error = float(np.max(abs(returned - expected)))
        weight_error = float(
            np.max(abs(w - [r["weight"] for r in answer["neighbors"]]))
        )
        sim_error = float(
            np.max(abs(scores[order] - [r["similarity"] for r in answer["neighbors"]]))
        )
        check(
            max(prob_error, weight_error, sim_error) < 1e-10
            and returned.min() > 0
            and abs(returned.sum() - 1) < 1e-12
            and abs(w.sum() - 1) < 1e-12,
            "Different posterior",
        )
        checks.append(
            dict(
                id=eye.ids[i],
                source=rows[i]["source"],
                nearest=answer["nearest_id"],
                weights_max_abs=weight_error,
                similarities_max_abs=sim_error,
                radicals_max_abs=prob_error,
                min_prob=float(returned.min()),
                record_sha256=sha256(
                    json.dumps(
                        answer,
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            )
        )
    result = dict(
        fit_sha256=FIT,
        audit_sha256=codh.file_hash(Path(__file__).resolve()),
        verified_crops=len(rows),
        categories=len(categories),
        conditional_probability_floor=float(prior.min() / 1024),
        normal_equations_max_abs=residual,
        bias_max_abs=bias_error,
        checks=checks,
        seconds=perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    out = ROOT / "references/evidence/seal_radical_eye"
    out.mkdir(exist_ok=True)
    with (out / "audit.json").open("x") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(codh.file_hash(out / "audit.json"))


if __name__ == "__main__":
    main()
