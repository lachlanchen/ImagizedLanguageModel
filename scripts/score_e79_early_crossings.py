"""Locate the registered equal-loss crossings using the retained 15-second GPU curves."""

import json
from pathlib import Path

import numpy as np

from ilm import mixer
from scripts import e64_view_mixer as e64
from scripts.e79_learner_over_like_text import FIRST, NETWORK_OPERATIONS, file_digest
from scripts.operations_per_token import learner
from scripts.write_tla_glossary import immutable


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e66b_like_text"
PUBLIC = ROOT / "references/evidence/e79_learner_over_like_text"
RUN = ROOT / "artifacts/e79_station/table_24"
REG = ROOT / "references/evidence/e79e/queue_binding.json"


def read(path):
    return json.loads(path.read_bytes())


def bracket(rows, loss, learner_cost):
    index = next(i for i, row in enumerate(rows) if row["test_bpc"] <= loss)
    assert index > 0 and rows[index - 1]["test_bpc"] > loss
    adjacent = rows[index - 1 : index + 1]
    ratios = [r["network_operations"] / learner_cost for r in adjacent]
    return dict(
        target_bpc=loss,
        learner_operations=learner_cost,
        checkpoints=adjacent,
        network_to_learner_operations=ratios,
        at_least_fifty=ratios[0] >= 50,
        fewer_than_fifty=ratios[1] < 50,
    )


def audit(setting, partial):
    folder = WORK / ("setting_" + setting)
    early = folder / "plain_early"
    pin = read(early / "qualification.json")
    activation = read(early / "activation.json")
    manifest = read(folder / "data/manifest.json")
    assert activation["queue_binding_sha256"] == file_digest(REG)
    assert activation["manifest_sha256"] == file_digest(folder / "data/manifest.json")
    assert activation["result_sha256"] == file_digest(
        WORK / ("setting_" + setting + ".json")
    )
    for name, key in (
        ("activation.json", "activation_sha256"),
        ("log.jsonl", "log_sha256"),
        ("checkpoint.pt", "checkpoint_sha256"),
    ):
        assert file_digest(early / name) == pin[key]
    ops = read(NETWORK_OPERATIONS)["network"]["operations_per_token_to_train"]
    rows = []
    log = list(map(json.loads, (early / "log.jsonl").read_text().splitlines()))
    assert len(log) == len(pin["evals_sha256"]) == len(pin["qualified_curve"])
    for entry, sealed in zip(log, pin["qualified_curve"], strict=True):
        path = early / "evals" / f"step_{entry['step']:08d}.npz"
        assert file_digest(path) == pin["evals_sha256"][path.name]
        with np.load(path) as saved:
            p = saved["test"].astype(np.float64)
            assert p.shape == (manifest["test_tokens"] - 1,) and np.all(
                (p > 0) & (p <= 1)
            )
            loss = float(
                -np.log2(p).mean()
                * manifest["test_tokens"]
                / manifest["test_characters"]
            )
        assert abs(loss - sealed["test_bpc"]) < 2e-6
        assert entry["tokens_seen"] * ops == sealed["network_operations"]
        assert (
            entry["tokens_seen"] == sealed["tokens"]
            and entry["trained_seconds"] == sealed["trained_seconds"]
        )
        rows.append(
            dict(
                sealed,
                step=entry["step"],
                test_bpc=loss,
                probabilities_sha256=pin["evals_sha256"][path.name],
            )
        )
    endpoint = min(rows, key=lambda r: abs(r["trained_seconds"] - 300))
    baseline = activation["plain_baseline"]["test"]["network"]
    delta = abs(endpoint["test_bpc"] - baseline)
    assert pin["qualification"]["eligible"] and delta <= 0.05
    comparison = partial["against_the_network"][setting]
    assert comparison["prediction_6"]["between"][0] == 0
    assert (
        comparison["prediction_6"]["trained_seconds"]
        == activation["plain_baseline"]["seconds"]
        == 300
    )
    assert abs(comparison["network_curve"][1]["test"] - baseline) < 2e-6
    return dict(
        calibration=dict(
            early_300s=endpoint, original_300s_bpc=baseline, absolute_difference=delta
        ),
        counting_learner=bracket(
            rows,
            comparison["learner_bits_per_character"],
            comparison["learner_operations"],
        ),
        qualified_checkpoints=rows,
        qualification_sha256=file_digest(early / "qualification.json"),
        activation_sha256=pin["activation_sha256"],
        checkpoint_sha256=pin["checkpoint_sha256"],
        log_sha256=pin["log_sha256"],
    )


def memory_cost():
    # Both builders use the identical first 6,477,372 training IDs for the token tree.
    a, b = [
        np.load(WORK / s / "train_tokens.npy", mmap_mode="r")[:FIRST]
        for s in ("A", "B")
    ]
    assert np.array_equal(a, b)
    run = read(RUN / "run.json")
    shape = RUN / "states/at_1048576/shape.npz"
    assert (
        file_digest(shape)
        == read(shape.parent / "progress.json")["files_sha256"][shape.name]
    )
    with np.load(shape) as saved:
        counts = np.bincount(a, minlength=run["signs"])
        cost = learner(
            mixer.views(**e64.CHINESE["views"]),
            {"length": saved["tree_length"]},
            counts,
        )
    assert cost["questions_per_token"] == run["operations"]["questions_per_token"]
    return cost


if __name__ == "__main__":
    path = PUBLIC / "result_24_only.json"
    partial = read(path)
    result = {s: audit(s, partial) for s in ("A", "B")}
    cost = memory_cost()
    previous = read(WORK / "setting_A.json")
    result["A"]["frozen_memory"] = bracket(
        result["A"]["qualified_checkpoints"],
        previous["test_bits_per_character"]["memory"],
        cost["operations_per_token"] * previous["manifest"]["train_tokens"],
    )
    result.update(
        frozen_memory_accounting=cost,
        partial_sha256=file_digest(path),
        queue_binding_sha256=file_digest(REG),
        checker_sha256=file_digest(Path(__file__)),
        network_accounting_sha256=file_digest(NETWORK_OPERATIONS),
    )
    target = PUBLIC / "qualified_early_crossings.json"
    immutable(target, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(file_digest(target))
