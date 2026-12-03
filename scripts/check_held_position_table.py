"""Recount the saved setting-B position table and compare source-record boundaries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.gap_by_position_held_out import EDGES


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_pin(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")


def summarize(start, net, learner):
    # Entry i is the most recent segment start for target token i + 1.
    indices = np.arange(1, len(start) + 1)
    eligible = (start > 0) & (start >= (indices - 1) // 512 * 512)
    distance = indices - start
    rows = []
    for low, end in zip(EDGES[:-1], EDGES[1:]):
        m = eligible & (low <= distance) & (distance < end)
        if m.any():
            rows.append(
                dict(
                    tokens_before=[low, None if end == EDGES[-1] else end - 1],
                    tokens=int(m.sum()),
                    network=round(float(net[m].mean()), 4),
                    learner=round(float(learner[m].mean()), 4),
                    learner_minus_network=round(float((learner[m] - net[m]).mean()), 4),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_table", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    table = read(args.paired_table)
    data = ROOT / table["data"]
    net_file, learner_file = ROOT / table["network"], ROOT / table["learner"]
    source = read(EVIDENCE / "e79_station/setting_b_data.json")
    net_receipt = read(EVIDENCE / "e66b_like_text/setting_B_plain_completed.json")
    checkpoint = read(learner_file.with_suffix(".json"))
    run = learner_file.parents[1]
    binding, finished = read(run / "input_binding.json"), read(run / "finished.json")
    if not (
        checkpoint["tokens"] == finished["train_tokens"] == binding["train_tokens"]
        and checkpoint["frozen"] == finished["at_the_end"]
        and checkpoint["binding"] == finished["binding"]
    ):
        raise ValueError("Expected a final frozen learner evaluation")
    if (
        table["seq"] != 512
        or table["line_end"] != binding["line_end"]
        or table["line_end"] != 201
    ):
        raise ValueError("Unexpected segmentation or window size")
    check_pin(net_file, net_receipt["evals_sha256"][net_file.name])
    check_pin(learner_file, checkpoint["eval_sha256"])
    for name in ("manifest.json", "roster.jsonl", "dev_tokens.npy", "test_tokens.npy"):
        check_pin(data / name, source["files_sha256"][name])
    check_pin(data / "manifest.json", binding["manifest_sha256"])
    roster = [json.loads(s) for s in (data / "roster.jsonl").read_bytes().splitlines()]
    starts = np.array([r["first_token"] for r in roster])
    result = dict(
        table_sha256=digest(args.paired_table),
        network_sha256=digest(net_file),
        learner_sha256=digest(learner_file),
        manifest_sha256=binding["manifest_sha256"],
        roster_sha256=source["files_sha256"]["roster.jsonl"],
        parts={},
    )
    base = 0
    with np.load(net_file) as network, np.load(learner_file) as memory:
        for name in ("dev", "test"):
            tokens = np.load(data / (name + "_tokens.npy"))
            if (
                sha256(tokens.tobytes()).hexdigest()
                != binding["data_sha256"][name + "_tokens"]
            ):
                raise ValueError("Token payload differs from the learner's bound input")
            positions = np.arange(1, len(tokens))
            after_newline = np.flatnonzero(tokens == 201) + 1
            newline_starts = np.r_[0, after_newline]
            recent = newline_starts[
                np.searchsorted(newline_starts, positions, side="right") - 1
            ]
            bits = memory[name + "_frozen"][1:].astype(np.float64)
            net = -np.log2(np.maximum(network[name].astype(np.float64), 1e-12))
            native = summarize(recent, net, bits)
            original = table["parts"][name]["by_tokens_of_the_passage_before"]
            for left, right in zip(native, original, strict=True):
                if any(right[key] != val for key, val in left.items()):
                    raise ValueError(
                        f"Different {name} newline bin {left['tokens_before']}"
                    )
            doc_start = (
                starts[np.searchsorted(starts, base + positions, side="right") - 1]
                - base
            )
            docs = summarize(doc_start, net, bits)
            result["parts"][name] = dict(
                newline_bins_verified=len(native),
                source_records_touched=int(np.unique(doc_start).size),
                source_record_bins=docs,
            )
            base += len(tokens)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
