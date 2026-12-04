"""Account for whole-board energy and stopped meanings on the fixed 48 requests."""

import argparse
import json
from math import isfinite
from zipfile import ZipFile

from scripts.compare_derivative_serving import PUBLIC
from scripts.etym import affix_definition_data as data
from scripts.write_tla_glossary import immutable


GPU = data.NATIVE.with_name("derivative_gpu_serving")
PROTOCOL = data.ROOT / "references/derivative_board_quality_protocol.md"
PROTOCOL_SHA = "de18d1ea2068b4563e3de8fa16315f07a81f65a40672155eb94cf00c1831d1e5"


def measured_joules(meter, complete):
    value = meter.get("joules")
    if (
        complete
        and meter.get("device")
        and type(value) in (int, float)
        and isfinite(value)
        and value >= 0
    ):
        return value
    return None


def account(rows, replay, gpu, qwen):
    data.check(
        len(rows) == len({r["id"] for r in rows}) == 48,
        "Expected 48 distinct recipients",
    )
    data.check(
        len(replay) <= len(rows) and len(replay) == gpu["completed_cases"],
        "Wrong GPU prefix length",
    )
    data.check(
        not gpu["completed"] or len(replay) == len(rows),
        "Incomplete GPU session marked complete",
    )
    matched, mismatches = set(), []
    for original, answer in zip(rows, replay):
        data.check(
            all(original[k] == answer[k] for k in ("id", "split", "source")),
            "Different GPU recipient",
        )
        same = (answer["png"], answer["stop"]) == (
            original["masked_png"],
            original["masked_stop"],
        )
        data.check(
            same == answer["parity"]["score_transfer"], "Inconsistent grade transfer"
        )
        if same:
            matched.add(answer["id"])
        else:
            mismatches.append(answer["id"])
    missing = [r["id"] for r in rows[len(replay) :]]
    full = gpu["completed"] and len(matched) == len(rows)
    data.check(
        full == gpu["all_scores_transfer"]
        and mismatches == gpu["mismatch_ids"]
        and missing == gpu["missing_ids"],
        "Inconsistent GPU replay counts",
    )

    physical = gpu["physical_uuid"]
    native_j = measured_joules(
        gpu["total_board"],
        gpu["completed"] and gpu["total_board"].get("device") == physical,
    )
    qwen_j = measured_joules(qwen, qwen.get("server_context_completed", False))
    same_board = bool(
        physical and physical == qwen.get("device") == gpu["total_board"].get("device")
    )
    reviewers = {}
    for reader in ("primary", "secondary"):
        splits = {}
        for split in data.SPLITS:
            panel = [r for r in rows if r["split"] == split]
            data.check(
                len(panel) == len({r["group"] for r in panel}) == 24,
                "Wrong family panel",
            )
            transferable = [r for r in panel if r["id"] in matched]
            splits[split] = dict(
                n=len(panel),
                transferred=len(transferable),
                transferred_native_whole=sum(r[reader]["masked"] for r in transferable),
                cpu_whole=sum(r[reader]["masked"] for r in panel),
                qwen_whole=sum(r[reader]["qwen"] for r in panel),
            )
        native_hits = (
            sum(s["transferred_native_whole"] for s in splits.values())
            if full
            else None
        )
        qwen_hits = sum(s["qwen_whole"] for s in splits.values())
        native_cost = (
            native_j / native_hits if native_j is not None and native_hits else None
        )
        qwen_cost = qwen_j / qwen_hits if qwen_j is not None and qwen_hits else None
        reviewers[reader] = dict(
            splits=splits,
            native_whole=native_hits,
            qwen_whole=qwen_hits,
            native_joules_per_whole=native_cost,
            qwen_joules_per_whole=qwen_cost,
            qwen_over_native_joules_per_whole=(
                qwen_cost / native_cost
                if same_board and qwen_cost and native_cost
                else None
            ),
        )
    return dict(
        expected=len(rows),
        completed_gpu=len(replay),
        exact_gpu_transfers=len(matched),
        all_scores_transfer=full,
        mismatch_ids=mismatches,
        missing_ids=missing,
        native_board_joules=native_j,
        qwen_board_joules=qwen_j,
        same_board=same_board,
        physical_uuid=physical,
        reviewers=reviewers,
        meter_scope="Whole GPU during each service interval. CPU and total host energy are unmeasured.",
        denominator="Each reviewer's observed stopped whole definitions across the 48 requests.",
    )


def score(serving_sha, gpu_sha):
    data.check(data.sha(PROTOCOL) == PROTOCOL_SHA, "Changed energy accounting protocol")
    serving = data.read(PUBLIC / "result.json", serving_sha)
    gpu = data.read(GPU / "result.json", gpu_sha)
    data.authenticate(serving["native"], serving["qwen"])
    outcome = data.read(data.RESERVATION.parent / "result.json", serving["assessment"])
    data.check(
        outcome["files"]["judgments.jsonl.gz"]
        == serving["judges"]
        == data.sha(data.RESERVATION.parent / "judgments.jsonl.gz"),
        "Detached quality assessment",
    )
    pins = gpu["bindings"]
    for folder, pin in ((data.NATIVE, serving["native"]), (data.QWEN, serving["qwen"])):
        data.check(
            pins[str((folder / "freeze.json").relative_to(data.ROOT))] == pin,
            "Different output release",
        )
    energy_path = data.QWEN / "board_energy.json"
    qwen = data.read(energy_path, pins[str(energy_path.relative_to(data.ROOT))])
    data.check(
        qwen["qwen_sha256"] == serving["qwen"]
        and qwen.get("joules") == gpu["qwen_total_board_joules"],
        "Different Qwen energy interval",
    )
    replay = list(data.records(GPU / "cases.jsonl.gz", gpu["files"]["cases.jsonl.gz"]))
    data.check(
        data.sha(GPU / "pixels.zip") == gpu["files"]["pixels.zip"],
        "Changed GPU image archive",
    )
    with ZipFile(GPU / "pixels.zip") as archive:
        for row in replay:
            for key in ("source", "png"):
                data.check(
                    data.digest(archive.read(row[key] + ".png")) == row[key],
                    "GPU image digest mismatch",
                )
    result = account(serving["cases"], replay, gpu, qwen)
    result.update(
        serving_sha256=serving_sha, gpu_sha256=gpu_sha, protocol_sha256=PROTOCOL_SHA
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving-sha", required=True)
    parser.add_argument("--gpu-sha", required=True)
    args = parser.parse_args()
    result = score(args.serving_sha, args.gpu_sha)
    path = PUBLIC / "board_quality.json"
    immutable(path, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(data.sha(path))
