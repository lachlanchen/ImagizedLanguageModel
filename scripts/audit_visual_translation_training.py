"""Independently recount both translation fits and the full-batch contrast on actual FIT inputs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.translation_writer import AlignmentWriter
from scripts.audit_visual_translation_memory import (
    MODEL,
    OUT,
    PARTITION_SHA,
    checked_json,
)
from scripts.etym import visual_translation_partition as data
from scripts import train_visual_translation_writer as runner

H, require = data.H, data.require
INDEX_SHA = "bcbd263335c71dd13e036af71bca25c1e59e8fce976858485753b113d58a2136"
ARMS = ("genuine", "permuted")


def donor_indices(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r.domain, r.weight)].append(i)
    donors = [-1] * len(rows)
    rng = random.Random(20261213)
    for group in sorted(groups):
        v = groups[group]
        rng.shuffle(v)
        for i, j in enumerate(v):
            donors[j] = v[(i + 1) % len(v)]
    require(sorted(donors) == list(range(len(rows))), "Non-permutation of exposure")
    return donors


def scalar_objective(vectors, teachers, labels, weights, nll):
    """Float64 rowwise log sums over the full batch, including all duplicate positives."""
    pred = np.asarray(vectors, dtype=np.float64)
    teach = np.asarray(teachers, dtype=np.float64)
    losses = []
    cos = np.einsum("ij,ij->i", pred, teach)
    for q, key in zip(pred, labels, strict=True):
        score = (teach @ q) / 0.07
        maximum = score.max()
        masses = np.exp(score - maximum)
        losses.append(math.log(masses.sum()) - math.log(masses[labels == key].sum()))
    return np.average([nll, 1 - cos, losses], axis=1, weights=weights)


@torch.inference_mode()
def check_batch(net, bank, ids, arm):
    values = runner.batch(net, bank, ids, arm)
    expected = ids if arm == "genuine" else [bank.donor[i] for i in ids]
    terms = scalar_objective(
        values[2].numpy(),
        bank.vectors[expected],
        bank.label[expected],
        bank.weight[ids].astype(np.float64),
        values[4].numpy(),
    )
    drift = float(np.max(np.abs(terms - values[1].numpy())))
    require(drift < 2e-5, "Scalar full-batch objective differs")
    labels = bank.label[expected]
    return dict(
        rows=len(ids),
        first_row=ids[0],
        positive_positions=int(np.sum(labels[:, None] == labels)),
        scalar_nll=float(terms[0]),
        scalar_cosine_loss=float(terms[1]),
        scalar_contrast=float(terms[2]),
        max_term_drift=drift,
    )


def recount(comparison_sha):
    comp = checked_json(MODEL / "comparison.json", comparison_sha)
    require(
        H(data.RECEIPT) == PARTITION_SHA
        and H(MODEL / "fit_index.jsonl.gz") == INDEX_SHA,
        "Unrecognized FIT inputs",
    )
    for n, h in comp["pins"].items():
        require(H(data.corpus.ROOT / n) == h, "Changed fitted binding " + n)
    rows = list(data.train())
    n = len(rows)
    donor = donor_indices(rows)
    targets = data.fit_targets()
    vectors = np.empty((n, 1024), np.float32)
    for i, (r, s) in enumerate(
        zip(rows, data.native.read_rows(MODEL / "fit_index.jsonl.gz"), strict=True)
    ):
        require(
            (
                s["id"],
                s["domain"],
                s["component"],
                s["weight"],
                s["teacher_index"],
                tuple(s["zh"]),
                tuple(s["en"]),
                s["donor_index"],
            )
            == (
                r.id,
                r.domain,
                r.component,
                r.weight,
                r.teacher_index,
                r.zh,
                r.en,
                donor[i],
            ),
            "Trainer FIT index differs",
        )
        vectors[i] = targets[r.id]
    sha = sha256(memoryview(vectors)).hexdigest()
    require(
        sha == comp["cohort"]["ordered_true_vector_sha256"],
        "True FIT vector table differs",
    )
    label = np.array([r.teacher_index for r in rows])
    weights = np.array([r.weight for r in rows], np.float32)
    marginal = Counter((r.domain, r.weight, r.teacher_index) for r in rows)
    require(
        marginal
        == Counter(
            (r.domain, r.weight, int(label[j]))
            for r, j in zip(rows, donor, strict=True)
        ),
        "Weighted within-domain label marginal changed",
    )
    schedule = []
    for epoch in range(8):
        indices = list(range(n))
        random.Random(20261214 + epoch).shuffle(indices)
        schedule.extend(indices[start : start + 64] for start in range(0, n, 64))
    sched_sha = sha256(
        (json.dumps(schedule, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    require(sched_sha == comp["schedule_sha256"], "Independent schedule differs")
    details = {}
    for arm in ARMS:
        dest = MODEL / arm
        report = checked_json(dest / "fit.json", comp["fit_sha256"][arm])
        for k, h in report["files"].items():
            require(H(dest / k) == h, "Changed terminal artifact")
        require(
            report["pins"] == comp["pins"]
            and report["schedule_sha256"] == sched_sha
            and report["epochs"] == 8
            and report["presentations"] == 8 * n
            and report["steps"] == len(schedule),
            "Inconsistent training receipt",
        )
        labels = label if arm == "genuine" else label[donor]
        n_events = 0
        n_squared = 0
        n_positive = 0
        multiple_batch = None
        max_drift = 0.0
        total_weight = []
        for step, (s, ix) in enumerate(
            zip(
                data.native.read_rows(dest / "training.jsonl.gz"), schedule, strict=True
            ),
            1,
        ):
            epoch = (step - 1) // math.ceil(n / 64) + 1
            event = sum(len(rows[i].en) + 1 for i in ix)
            sum_w = float(weights[ix].sum(dtype=np.float64))
            rate = (
                0.0006 * step / 256
                if step <= 256
                else 0.00006
                + 0.00054
                * (1 + math.cos(math.pi * (step - 256) / (len(schedule) - 256)))
                / 2
            )
            require(
                s["indices"] == ix
                and s["step"] == step
                and s["epoch"] == epoch
                and s["weight_sum"] == sum_w
                and s["target_events"] == event
                and s["domains"] == Counter(rows[i].domain for i in ix)
                and abs(s["lr"] - rate) < 1e-16,
                "Wrong batch/exposure",
            )
            require(
                all(
                    math.isfinite(s[k])
                    for k in ("loss", "nll", "assigned_cosine", "contrast", "grad_norm")
                )
                and s["contrast"] >= -1e-5
                and s["grad_norm"] >= 0,
                "Nonfinite or impossible training statistic",
            )
            max_drift = max(
                max_drift,
                abs(
                    s["loss"]
                    - (s["nll"] + 1 - s["assigned_cosine"] + 0.25 * s["contrast"])
                ),
            )
            total_weight.append(sum_w)
            n_events += event
            n_squared += len(ix) ** 2
            pos = sum(k * k for k in Counter(labels[ix]).values())
            n_positive += pos
            if pos > len(ix) and multiple_batch is None:
                multiple_batch = ix
        require(
            max_drift < 1e-5
            and n_events == report["target_events"]
            and report["initial_sha256"] == comp["initial_sha256"],
            "Training accounting mismatch",
        )
        net, inv = AlignmentWriter.load(dest)
        require(
            runner.state_hash(net) == report["terminal_sha256"],
            "Different terminal parameters",
        )
        torch.manual_seed(20261212)
        initial = AlignmentWriter(inv)
        require(
            runner.state_hash(initial) == report["initial_sha256"],
            "Seeded initial parameters differ",
        )
        bank = SimpleNamespace(
            src=[inv.ids_of(r.zh) for r in rows],
            tgt=[(*inv.ids_of(r.en), motor.END) for r in rows],
            n=n,
            weight=weights,
            label=label,
            donor=donor,
            vectors=vectors,
        )
        replay = {}
        for tag, model in [("initial", initial), ("final", net)]:
            p = runner.probe(model, bank, arm)
            drift = {k: abs(p[k] - report["probe_" + tag][k]) for k in p if k != "rows"}
            require(max(drift.values()) < 0.002, "Fixed probe differs from GPU release")
            replay[tag] = dict(cpu=p, absolute_drift=drift)
        net.eval()
        # Use actually scheduled cohorts, including the epoch's shorter last batch.
        samples = [multiple_batch or schedule[0], schedule[math.ceil(n / 64) - 1]]
        details[arm] = dict(
            steps=len(schedule),
            epochs=8,
            presentations=8 * n,
            sum_float32_row_weights=math.fsum(total_weight),
            target_events_including_eos=n_events,
            full_batch_pairs=n_squared,
            positive_positions=n_positive,
            extra_duplicate_positive_positions=n_positive - 8 * n,
            max_logged_objective_drift=max_drift,
            probe=replay,
            full_batch_cpu_replays=[check_batch(net, bank, ix, arm) for ix in samples],
            initial_sha256=report["initial_sha256"],
            terminal_sha256=report["terminal_sha256"],
            safetensors_sha256=report["files"]["writer.safetensors"],
            training_ledger_sha256=report["files"]["training.jsonl.gz"],
            cgroup=report["cgroup"],
            cpu_affinity=report["cpu_affinity"],
            seconds=report["seconds"],
            gpu_peak=report["peak_gpu_bytes"],
            resumed_from=report["resumed_from"],
        )
    result = dict(
        comparison_sha256=comparison_sha,
        fit_index_sha256=INDEX_SHA,
        partition_sha256=PARTITION_SHA,
        implementation_sha256=H(Path(__file__)),
        schedule_sha256=sched_sha,
        parameters=report["parameters"],
        ordered_true_vector_sha256=sha,
        fit_rows=n,
        distinct_teacher_indices=len(set(label)),
        fixed_rows=sum(i == d for i, d in enumerate(donor)),
        same_teacher=sum(label == label[donor]).item(),
        identical_weighted_label_marginals=True,
        arms=details,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    data.corpus.dump(OUT / "training.json", result)
    print("Verified both training ledgers", H(OUT / "training.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-sha256", required=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    recount(parser.parse_args().comparison_sha256)
