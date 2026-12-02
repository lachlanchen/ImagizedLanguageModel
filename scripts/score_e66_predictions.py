"""Score the five E66 predictions from the two completed, receipt-verified CPU-readable logs."""

from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/e66_workstation"
REF = ROOT / "references"
OUT = REF / "evidence/e66_registered_decision.json"
PROTOCOL = REF / "training_beside_the_mixer_protocol.md"
UNITS = REF / "evidence/e66_character_units.json"
PROTOCOL_SHA = "d79a3078845897c092090536c5e1d632299f2ece8a18c92e2748a87ecb94592e"
UNITS_SHA = "81c227f19d37ae02dfd0e5dbb33bb28e6fea97a6cd92f1ff46c2881cc677492f"
MEMORY_SECONDS = 2655.5
NETWORK = "network_second_half"
INTERVAL = 300
BUDGET = 7200


def digest(raw):
    return sha256(raw).hexdigest()


def difference(a, b):
    # Use the recorded decimal values at the inclusive 0.05 threshold.
    return float(Decimal(str(a)) - Decimal(str(b)))


def score_at(row, metric):
    return row["bits_per_character"][metric]


def load_verified():
    receipt = WORK / "verified/workstation.json"
    marker = WORK / "mixer/complete"
    if not marker.is_file() or not receipt.is_file():
        raise SystemExit("Waiting for mixer/complete and verified/workstation.json")
    raw = receipt.read_bytes()
    report = json.loads(raw)
    if set(report["runs"]) != {"plain", "mixer"} or report["inputs"]["train_tokens"] != 50_000_000:
        raise ValueError("Expected the verified 50-million-token plain/mixer comparison")
    runs, hashes = {}, {}
    for arm in ("plain", "mixer"):
        info = report["runs"][arm]
        end = datetime.fromisoformat((WORK / arm / "complete").read_text().strip())
        if end != datetime.fromisoformat(info["end"]):
            raise ValueError(f"{arm} completion marker disagrees with the receipt")
        log = (receipt.parent / f"{arm}.jsonl").read_bytes()
        hashes[arm] = digest(log)
        if hashes[arm] != info["log_sha256"] or log != (WORK / arm / "log.jsonl").read_bytes():
            raise ValueError(f"{arm} exported log does not match the completed original and receipt")
        rows = [json.loads(s) for s in log.splitlines() if s.strip()]
        if (
            len(rows) != info["evaluations"]
            or len(rows) != BUDGET // INTERVAL + 1
            or rows[-1] != info["final"]
            or rows[-1]["trained_seconds"] < BUDGET
            or rows[-1]["trained_seconds"] != info["measured_gpu_training_seconds"]
        ):
            raise ValueError(f"{arm} is missing the registered observations or verified endpoint")
        for i, row in enumerate(rows):
            t = row["trained_seconds"]
            if (
                not math.isfinite(t)
                or round(t / INTERVAL) != i
                or row["mode"] != arm
                or row["tokens_seen"] != row["step"] * 16384
                or (i and row["step"] <= rows[i - 1]["step"])
                or (i == 0 and (row["step"] != 0 or t != 0))
            ):
                raise ValueError(f"{arm} log is out of schedule at observation {i}")
            metrics = row["bits_per_character"]
            if not {"network", NETWORK} <= metrics.keys() or not all(
                math.isfinite(v) for v in metrics.values()
            ):
                raise ValueError("Missing or nonfinite network score")
            if arm == "mixer" and ("joined" not in metrics or not 0 <= metrics["share"] <= 1):
                raise ValueError("Invalid joined evaluation")
        runs[arm] = rows
    if runs["mixer"][0]["memory_seconds"] != MEMORY_SECONDS:
        raise ValueError("Mixer preparation time differs from the registered workstation charge")
    if any(r["memory_seconds"] != 0 for r in runs["plain"]):
        raise ValueError("Unexpected plain memory charge")
    return report, runs, dict(workstation=digest(raw), logs=hashes)


def denominator(report, runs, hashes):
    raw = UNITS.read_bytes()
    if digest(raw) != UNITS_SHA or digest(PROTOCOL.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("Protocol or character audit changed")
    audit = json.loads(raw)
    if (
        hashes["plain"] != audit["original_log"]
        or not audit["complete_exact_decode"]
        or audit["tokenizer_revision"] != report["inputs"]["tokenizer_revision"]
    ):
        raise ValueError("Character audit is for different observations")
    units = {}
    for name, metric in (("paired", NETWORK), ("full", "network")):
        span = audit["spans"][name]
        lo, hi = span["start_token"], span["end_token_exclusive"]
        nchar = span["end_character_exclusive"] - span["start_character"]
        scale = (audit["all_characters"] / audit["all_tokens"]) / (nchar / (hi - lo))
        if (
            not span["exact_decode"]
            or any(span["shared_boundary"])
            or span["character_count"] != [nchar, nchar]
            or span["scale"] != [scale, scale]
        ):
            raise ValueError("Character interval or rescaling is ambiguous")
        for old, row in zip(span["plain_curve"], runs["plain"], strict=True):
            if (old["step"], old["seconds"], old["registered"]) != (
                row["step"],
                row["trained_seconds"],
                score_at(row, metric),
            ):
                raise ValueError("Audited plain curve differs from verified curve")
        units[name] = dict(
            target_tokens=hi - lo, evaluated_unicode_characters=nchar, registered_to_literal_factor=scale
        )
    return units


def best(rows, metric):
    r = min(rows, key=lambda row: score_at(row, metric))
    return dict(trained_seconds=r["trained_seconds"], step=r["step"], registered_bpc=score_at(r, metric))


def time_to_quality(plain, fifteen, scale):
    target = score_at(fifteen, "joined")
    cost = float(Decimal(str(fifteen["trained_seconds"])) + Decimal(str(MEMORY_SECONDS)))
    required = 2 * cost
    first = next((r for r in plain if score_at(r, NETWORK) <= target), None)
    end = plain[-1]["trained_seconds"]
    hit = first["trained_seconds"] if first is not None else None
    if hit is not None:
        status = "pass" if hit >= required else "fail"
    else:
        status = "pass" if end >= required else "undetermined"
    return dict(
        status=status,
        comparison="first logged plain score <= the 15-minute joined score",
        mixer_trained_seconds=fifteen["trained_seconds"],
        memory_seconds_charged_once=MEMORY_SECONDS,
        mixer_total_seconds=cost,
        twice_mixer_total_seconds=required,
        target_registered_bpc=target,
        target_literal_bpc=target * scale,
        plain_checkpoints=len(plain),
        plain_best=best(plain, NETWORK),
        plain_followup_seconds=end,
        qualifying_plain_checkpoints=sum(score_at(r, NETWORK) <= target for r in plain),
        first_observed_plain_hit_seconds=hit,
        right_censored=hit is None,
        observed_plain_time=dict(
            relation=">" if hit is None else "=", seconds=end if hit is None else hit
        ),
        observed_plain_to_mixer_ratio=dict(
            relation=">" if hit is None else "=", value=(end if hit is None else hit) / cost
        ),
        resolution="Five-minute evaluations. Between-checkpoint crossings are unobserved; a censored time has no measured upper bound.",
    )


def predictions(runs, units):
    plain, mixer = runs["plain"], runs["mixer"]
    scale = units["paired"]["registered_to_literal_factor"]
    curve = []
    for i, (p, m) in enumerate(zip(plain, mixer, strict=True)):
        p_score, m_score = score_at(p, NETWORK), score_at(m, "joined")
        curve.append(
            dict(
                nominal_training_seconds=i * INTERVAL,
                plain_seconds=p["trained_seconds"],
                mixer_seconds=m["trained_seconds"],
                plain_registered_bpc=p_score,
                joined_registered_bpc=m_score,
                plain_minus_joined_registered_bpc=difference(p_score, m_score),
            )
        )
    assessed = curve[1:]
    failures = [
        r["nominal_training_seconds"] for r in assessed if r["plain_minus_joined_registered_bpc"] <= 0
    ]
    late = [s for s in failures if s > 1800]
    p1 = dict(
        status="fail" if failures else "pass",
        tested_checkpoints=len(assessed),
        ahead_count=len(assessed) - len(failures),
        failed_nominal_seconds=failures,
        failed_after_half_hour=late,
        minimum_lead_registered_bpc=min(r["plain_minus_joined_registered_bpc"] for r in assessed),
        pairing="Pair by scheduled training checkpoint. The initial evaluation at zero is first and is excluded.",
        max_actual_time_difference_seconds=max(
            abs(difference(r["plain_seconds"], r["mixer_seconds"])) for r in assessed
        ),
        observations=curve,
    )
    p2 = time_to_quality(plain, mixer[900 // INTERVAL], scale)
    p, m = plain[-1], mixer[-1]
    gap = curve[-1]["plain_minus_joined_registered_bpc"]
    p3 = dict(
        status="pass" if gap >= 0.05 else "fail",
        required_registered_lead=0.05,
        required_equivalent_literal_lead=0.05 * scale,
        plain_registered_bpc=score_at(p, NETWORK),
        joined_registered_bpc=score_at(m, "joined"),
        plain_literal_bpc=score_at(p, NETWORK) * scale,
        joined_literal_bpc=score_at(m, "joined") * scale,
        plain_minus_joined_registered_bpc=gap,
        plain_minus_joined_literal_bpc=gap * scale,
        fitted_memory_share=score_at(m, "share"),
    )

    def alone(metric, factor):
        mp, pp = score_at(m, metric), score_at(p, metric)
        return dict(
            mixer_network_registered_bpc=mp,
            plain_network_registered_bpc=pp,
            mixer_minus_plain_registered_bpc=difference(mp, pp),
            mixer_network_literal_bpc=mp * factor,
            plain_network_literal_bpc=pp * factor,
            mixer_minus_plain_literal_bpc=difference(mp, pp) * factor,
        )

    p4 = dict(
        status="pass" if score_at(m, NETWORK) > score_at(p, NETWORK) else "fail",
        paired=alone(NETWORK, scale),
        full_positions_supplement=alone("network", units["full"]["registered_to_literal_factor"]),
    )
    p5 = dict(status="untested", reason="No optional count-memory arm in the verified receipt.")
    return dict(P1=p1, P2=p2, P3=p3, P4=p4, P5=p5)


def result():
    report, runs, hashes = load_verified()
    units = denominator(report, runs, hashes["logs"])
    pred = predictions(runs, units)
    p1, p2, p3 = [pred[k] for k in ("P1", "P2", "P3")]
    if p1["failed_after_half_hour"]:
        decision = "failure_at_this_size"
    elif p2["status"] == "pass" and p3["status"] == "pass":
        decision = "more_efficient_at_equal_quality_on_the_registered_observations"
    elif p2["status"] == "pass" and p3["status"] == "fail":
        decision = "head_start_without_registered_lasting_gain"
    elif p2["status"] == "undetermined" and p3["status"] == "pass":
        decision = "equal_quality_efficiency_undetermined"
    else:
        decision = "equal_quality_efficiency_criterion_not_met"
    return dict(
        experiment="E66",
        protocol=str(PROTOCOL.relative_to(ROOT)),
        protocol_sha256=PROTOCOL_SHA,
        character_audit_sha256=UNITS_SHA,
        scorer_sha256=digest(Path(__file__).read_bytes()),
        verified_sha256=hashes,
        inputs=report["inputs"],
        gpu=report["gpu"],
        model=report["model"],
        units=units,
        primary_metrics={"plain": NETWORK, "mixer": "joined"},
        endpoint_training_seconds={arm: rows[-1]["trained_seconds"] for arm, rows in runs.items()},
        measured_memory_seconds=sorted({r["memory_seconds"] for r in runs["mixer"]}),
        evaluation="The join fits its share on the first half. P1–P4 compare the same held second-half positions in the registered units.",
        predictions=pred,
        decision=decision,
        efficiency_P2_and_P3=p2["status"] == "pass" and p3["status"] == "pass",
        failure_after_half_hour=bool(p1["failed_after_half_hour"]),
        scope="Same-prefix token prediction with an online mixer. Training time excludes periodic evaluations; P2 includes mixer preparation.",
    )


def main():
    report = result()
    data = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    # An observing reader sees either no receipt or the complete receipt.
    with NamedTemporaryFile(dir=OUT.parent) as stage:
        stage.write(data)
        stage.flush()
        try:
            os.link(stage.name, OUT)
        except FileExistsError:
            if OUT.read_bytes() != data:
                raise ValueError(f"Existing result differs: {OUT}") from None
    print(json.dumps({k: v["status"] for k, v in report["predictions"].items()}))
    print(report["decision"])


if __name__ == "__main__":
    main()
