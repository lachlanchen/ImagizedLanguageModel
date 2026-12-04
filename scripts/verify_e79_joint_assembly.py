"""Authenticate the two completed E79 runs, assemble once and check the joint result."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATION = Path("artifacts/e79_station")
DATA = Path("artifacts/e66b_like_text")
PUBLIC = Path("references/evidence/e79_learner_over_like_text")
CORE = Path("scripts/e79_learner_over_like_text.py")
PRIOR = Path("references/evidence/e79_24_mixture_recount/result.json")
N = 339_389_076
PINS = {
    CORE: "52c9d26a21d106cab1ba52bce6745eec4fa8c2f81a9705937e3554070753fbf6",
    Path(
        "scripts/e79_network_comparison.py"
    ): "852e40519014bd32df4f39d7658208310d92f425788a4984f97926b924ae2070",
    Path(
        "references/learner_over_like_text_protocol.md"
    ): "d2ebb42c153ba4afb9feb1d22fca02d87bfc61cb427502b32088d2d7fcf7b001",
    Path(
        "references/evidence/minimind_baseline/operations_per_token.json"
    ): "a29e0117ac990f8d3bf71d20aebdd94f4099dcbe2a3aa431d9cb44613d5dfc3f",
    PRIOR: "ea4c0c27734998bae8ba19060acbaf93372d42325f29432f5e8652a26809362c",
    PUBLIC
    / "result_24_only.json": "4cf691d5cf142b94baec6c81c959cd3be8ddea023003324b31d549f2d0656a82",
    PUBLIC
    / "qualified_early_crossings.json": "405a504875f902f94a41c977a93bb2e718097d0c7a698bd6d59cc9e6c0c54b81",
    PUBLIC
    / "network_mixture_boundary.json": "d998f31e1fcbb7963f2f236aabe09968db526a81f0bd3dc9fddbf91be376777c",
    STATION
    / "activation.json": "ea1f6fb02dc2a9562c9d3834ac48ab2c51f1a85362c7c221b08eac7779e67e3f",
    STATION
    / "table_24/run.json": "f1e2f147aaa525ac30cf38119bbf842eeb7b7f5f9a73dec1c634fbbb0abcc4f0",
    STATION
    / "table_25/run.json": "a1435cd63bd73d8b1f0d600bed7f318a05a038ef5ea192a81f3032ec6638faa7",
    STATION
    / "table_24/finished.json": "28cbca89e29471d323ee781f5879f13de940eeee9c5319a33e9e410f7d3113e7",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sealed(path):
    obj = read(path)
    require(
        obj["receipt_sha256"]
        == signature({k: v for k, v in obj.items() if k != "receipt_sha256"}),
        str(path),
    )
    return obj


def check_arm(bits):
    folder = STATION / f"table_{bits}"
    cfg = read(folder / "run.json")
    end = sealed(folder / "finished.json")
    points = sorted([2**k for k in range(20, 29)] + [50_000_000, N])
    require(
        cfg["points"] == points
        and cfg["bits"] == end["bits"] == bits
        and cfg["smoke_test"] is end["smoke_test"] is False
        and cfg["recipe"] == end["recipe"] == "e78r"
        and cfg["train_tokens"] == end["train_tokens"] == N
        and cfg["data_setting"] == "B"
        and cfg["also"]["data_setting"] == "A"
        and end["binding"] == signature(cfg)
        and end["evaluations"] == len(points),
        f"Unexpected table {bits} completion",
    )
    ledger = folder / "measurements.jsonl"
    require(sha(ledger) == end["ledger_sha256"], f"Changed {ledger}")
    rows = list(map(json.loads, ledger.read_bytes().splitlines()))
    files = {}
    for point, row in zip(points, rows, strict=True):
        prefix = folder / f"evals/at_{point}"
        archive = prefix.with_suffix(".npz")
        require(
            row == sealed(prefix.with_suffix(".json"))
            and row["binding"] == end["binding"]
            and row["tokens"] == point
            and sha(archive) == row["eval_sha256"],
            str(prefix),
        )
        state = sealed(folder / f"states/at_{point}/progress.json")
        require(
            state["binding"] == row["binding"]
            and state["digest"] == row["state_digest"],
            str(prefix),
        )
        files[archive.name] = row["eval_sha256"]
    require(end["at_the_end"] == rows[-1]["frozen"], "Terminal loss/ledger mismatch")
    return dict(
        finished_sha256=sha(folder / "finished.json"),
        finished_payload_sha256=end["receipt_sha256"],
        run_sha256=sha(folder / "run.json"),
        ledger_sha256=sha(ledger),
        evaluations=files,
        frozen=end["at_the_end"],
        peak_rss_bytes=end["peak_rss_bytes"],
        admitted_bytes=end["admitted_bytes"],
    )


def difference(point):
    arrays = []
    for bits in (24, 25):
        path = STATION / f"table_{bits}/evals/at_{point}.npz"
        with np.load(path, allow_pickle=False) as a:
            arrays.append(a["test_frozen"][1:].astype(np.float64))
    require(
        all(a.shape == (65535,) and np.isfinite(a).all() for a in arrays),
        "Wrong test vectors",
    )
    d = arrays[0] - arrays[1]
    n = len(d) // 512
    blocks = [math.fsum(d[j * 512 : (j + 1) * 512]) / 512 for j in range(n)]
    mean = math.fsum(d) / len(d)
    half = 1.96 * statistics.stdev(blocks) / math.sqrt(n)
    return dict(mean=mean, lo=mean - half, hi=mean + half, blocks=n)


def check_joint(result, arms):
    partial = read(PUBLIC / "result_24_only.json")
    for key in (
        "protocol",
        "recipe",
        "smoke_test",
        "train_tokens",
        "against_the_network",
    ):
        require(partial[key] == result[key], f"Changed partial field {key}")
    require(
        set(result["runs"]) == {"24", "25"}
        and partial["runs"]["24"] == result["runs"]["24"],
        "Small arm differs",
    )
    p = result["predictions"]
    for key in ("more_text_keeps_paying", "the_level", "freezing_costs_little"):
        require(
            partial["predictions"][key] == p[key], f"Changed small prediction {key}"
        )
    for key in ("the_article_takes_this_curve", "a_second_stage_over_more_text"):
        require(
            result["decisions"][key] == partial["decisions"][key],
            f"Changed decision {key}",
        )
    contrasts = {
        key: difference(point)
        for key, point in (("after_2_24", 2**24), ("at_the_end", N))
    }
    for label, interval in contrasts.items():
        for key, value in interval.items():
            require(
                math.isclose(
                    value,
                    p["larger_tables_pay_late"][label][key],
                    abs_tol=1e-12,
                    rel_tol=0,
                ),
                f"Independent contrast differs at {label}/{key}",
            )
    late = contrasts["at_the_end"]
    pays = (
        abs(contrasts["after_2_24"]["mean"]) < 0.02
        and late["mean"] >= 0.02
        and late["lo"] > 0
    )
    ratios = {b: r["peak_rss_bytes"] / r["admitted_bytes"] for b, r in arms.items()}
    require(
        p["larger_tables_pay_late"]["held"] == pays
        and result["decisions"]["its_cells_log2"] == (25 if pays else 24),
        "Table decision differs",
    )
    require(
        p["the_memory_is_as_admitted"]
        == dict(peak_over_admitted=ratios, held=max(ratios.values()) <= 1),
        "Memory decision differs",
    )
    return dict(
        test_bits_per_token_small_minus_large=contrasts,
        peak_over_admitted=ratios,
        decisions=result["decisions"],
        predictions={key: value["held"] for key, value in p.items()},
        small_arm_and_both_network_comparisons_match_partial=True,
    )


def publish(path, dest):
    # link(2) publishes complete bytes without replacing a previous publication.
    try:
        os.link(path, dest)
    except FileExistsError:
        require(
            path.read_bytes() == dest.read_bytes(), f"Conflicting existing file {dest}"
        )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--preflight", action="store_true")
    preflight = args.parse_args().preflight
    os.chdir(ROOT)
    require(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    for path, digest in PINS.items():
        require(sha(path) == digest, f"Changed {path}")
    prior = read(PRIOR)["bindings"]
    for s in ("A", "B"):
        root = DATA / f"setting_{s}"
        log = root / "plain/log.jsonl"
        require(sha(log) == prior[str(log)], f"Changed {log}")
        require(
            sha(root / "data/manifest.json") == prior[str(DATA / s / "manifest.json")],
            f"Changed {s} manifest",
        )
        for row in map(json.loads, log.read_bytes().splitlines()):
            archive = root / f"plain/evals/step_{row['step']:08d}.npz"
            require(sha(archive) == prior[str(archive)], f"Changed {archive}")
    arms = {"24": check_arm(24)}
    if preflight:
        print(
            "Verified station, official assembler, completed small arm and both original network curves."
        )
        return
    arms["25"] = check_arm(25)
    folders = [str(STATION / f"table_{b}") for b in arms]
    with tempfile.TemporaryDirectory(prefix=".assemble-", dir=PUBLIC) as tmp:
        result = Path(tmp) / "result.json"
        subprocess.run(
            [
                sys.executable,
                str(CORE),
                "assemble",
                "--runs",
                *folders,
                "--e66b-a",
                str(DATA / "setting_A"),
                "--e66b-b",
                str(DATA / "setting_B"),
                "--out",
                str(result),
            ],
            check=True,
        )
        summary = check_joint(read(result), arms)
        verify = Path(tmp) / "assembly_verification.json"
        verify.write_text(
            json.dumps(
                dict(
                    **summary,
                    arms=arms,
                    result_sha256=sha(result),
                    verifier_sha256=sha(Path(__file__)),
                    bindings={str(k): v for k, v in PINS.items()},
                ),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        publish(result, PUBLIC / result.name)
        publish(verify, PUBLIC / verify.name)
        print(f"Joint result {sha(result)}; verification {sha(verify)}")


if __name__ == "__main__":
    main()
