"""Validate like-text network curves and distinguish censoring from an observed crossing."""

import hashlib
import json

import numpy as np


def verified_curve(run, network, part_prefix, token_count, learner_cost, network_per_token):
    """Recount both losses at every observed checkpoint on the learner's bound split."""
    config = json.loads((run / "run.json").read_bytes())
    if part_prefix not in ("", "also_"):
        raise ValueError("Unknown comparison interval")
    bound = config["also"] if part_prefix == "also_" else config
    manifest = json.loads((network / "data/manifest.json").read_bytes())
    if manifest["sha256"] != bound["data_sha256"] or token_count != manifest["train_tokens"]:
        raise ValueError("Network and learner do not share the same training and held tokens")
    for part in ("dev", "test"):
        tokens = np.load(network / f"data/{part}_tokens.npy", mmap_mode="r")
        if tokens.shape != (manifest[f"{part}_tokens"],) or hashlib.sha256(tokens).hexdigest() != manifest["sha256"][f"{part}_tokens"]:
            raise ValueError(f"Changed held token array for {part}")

    log = [json.loads(line) for line in (network / "plain/log.jsonl").read_text().splitlines() if line.strip()]
    if not log:
        raise ValueError("No network checkpoints")
    curve = []
    for row in log:
        step, seen, seconds = row["step"], row["tokens_seen"], row["trained_seconds"]
        if row["mode"] != "plain" or (curve and (step <= curve[-1]["step"] or seen <= curve[-1]["tokens_seen"] or seconds < curve[-1]["trained_seconds"])):
            raise ValueError("Expected the plain network and increasing checkpoint positions")
        item = dict(step=step, tokens_seen=seen, trained_seconds=seconds,
                    arithmetic_over_the_learners=seen * network_per_token / learner_cost)
        with np.load(network / "plain/evals" / f"step_{step:08d}.npz") as saved:
            for part in ("dev", "test"):
                p = np.asarray(saved[part], dtype=np.float64)
                n = manifest[f"{part}_tokens"]
                if p.shape != (n - 1,) or not np.all(np.isfinite(p) & (p > 0) & (p <= 1)):
                    raise ValueError(f"Invalid {part} probabilities at step {step}")
                value = float(-np.log2(np.maximum(p, 1e-12)).mean() * n / manifest[f"{part}_characters"])
                if abs(value - row["bits_per_character"][part]["network"]) > 2e-4:
                    raise ValueError(f"Logged {part} loss disagrees with saved probabilities at step {step}")
                item[part] = value
        curve.append(item)
    return log, curve


def compare_at_checkpoints(curve, target_loss, *, seconds_limit=7200, factor=50):
    """The registered time alternative and numerical factor answer different questions."""
    for i, row in enumerate(curve):
        if row["test"] > target_loss:
            continue
        low = curve[i - 1]["arithmetic_over_the_learners"] if i else 0.
        high = row["arithmetic_over_the_learners"]
        factor_held = True if low >= factor else False if high < factor else None
        return dict(reached=True, between=[low, high], trained_seconds=row["trained_seconds"],
                    held=factor_held is True, decided=factor_held is not None,
                    factor_supported_at_checkpoints=factor_held,
                    observed_ratio_first_reaching=high, timed_out=False)

    last = curve[-1]
    observed = last["arithmetic_over_the_learners"]
    timed_out = last["trained_seconds"] >= seconds_limit
    return dict(reached=False, timed_out=timed_out, at_least=observed,
                trained_seconds=last["trained_seconds"], held=timed_out or observed >= factor,
                decided=timed_out or observed >= factor,
                factor_supported_at_checkpoints=True if observed >= factor else None,
                observed_ratio_first_reaching=None)
