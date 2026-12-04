"""Measure one cold, serial GPU replay of the fixed 48 pictured definition requests."""

import argparse
import base64
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns
from zipfile import ZipFile, ZIP_DEFLATED

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data
from scripts.observe_derivative_board_energy import difference, snapshot
from scripts import queue_derivative_qwen as qwen

ROOT = data.ROOT
WORK = ROOT / "artifacts/derivative_gpu_serving"
PUBLIC = data.NATIVE.with_name("derivative_gpu_serving")
PROTOCOL = ROOT / "references/derivative_gpu_serving_protocol.md"
PROTOCOL_SHA = "29c9b049f6081a1074c194a1b1b485cdcb2e2b5fa5ed0f27850247c3963e2599"


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def verify_exit(unit, native_sha, qwen_sha, state):
    data.check(
        qwen.successful(unit)
        and unit["unit"] == qwen.UNIT
        and state == "inactive"
        and unit["native_sha256"] == native_sha
        and unit["qwen_sha256"] == qwen_sha
        and unit["INVOCATION_ID"],
        "Qwen service has not successfully exited for these releases",
    )


def input_material(native_sha, qwen_sha):
    unit = read(data.QWEN / "unit.json")
    verify_exit(
        unit,
        native_sha,
        qwen_sha,
        qwen.command(
            "systemctl", "--user", "show", qwen.UNIT, "-p", "ActiveState", "--value"
        ),
    )
    data.check(data.sha(PROTOCOL) == PROTOCOL_SHA, "Changed serving protocol")
    data.authenticate(native_sha, qwen_sha)
    sealed = read(data.NATIVE / "freeze.json")
    model = ROOT / "models/derivative_mask_writer/fit.json"
    data.check(
        sealed["bindings"].get(str(model.relative_to(ROOT))) == data.sha(model),
        "Unbound masked fit",
    )
    data.check(
        unit["board_energy_sha256"] == data.sha(data.QWEN / "board_energy.json")
        and unit["cost_sha256"] == data.sha(data.QWEN / "cost.json"),
        "Changed Qwen costs",
    )
    other_energy = read(data.QWEN / "board_energy.json")
    data.check(
        other_energy["invocation"] == unit["INVOCATION_ID"]
        and other_energy["requests_sha256"] == qwen.REQUEST_PIN
        and other_energy["qwen_sha256"] == qwen_sha,
        "Unmatched Qwen meter",
    )
    requests = data.read(data.QWEN / "requests.json", qwen.REQUEST_PIN)
    panel = data.read(data.RESERVATION, qwen.PANEL_PIN)["cases"]
    data.check(all(len(panel[s]) == 24 for s in data.SPLITS), "Panel count differs")
    data.check(
        requests["requests_sha256"] == data.sha(data.QWEN / "requests.zip"),
        "Changed wire archive",
    )
    cases, pages, expected = [], {}, {}
    with ZipFile(data.QWEN / "requests.zip") as archive:
        for request, entry in zip(
            requests["cases"], panel["dev"] + panel["test"], strict=True
        ):
            body = archive.read(request["request_member"])
            source = base64.b64decode(
                json.loads(body)["messages"][1]["images"][0], validate=True
            )
            data.check(
                all(entry[k] == request[k] for k in entry)
                and data.digest(body) == request["request_sha256"]
                and data.digest(source) == entry["source"],
                "Detached wire source",
            )
            cases.append({k: entry[k] for k in ("id", "split", "source")})
            pages[entry["source"]] = source
    selected = {row["id"]: row for row in cases}
    data.check(len(selected) == 48, "Repeated panel address")
    for split in data.SPLITS:
        name = split + ".emissions.jsonl.gz"
        with ZipFile(data.NATIVE / (split + ".pixels.zip")) as archive:
            for row in data.records(data.NATIVE / name, sealed["files"][name]):
                if row["id"] in selected:
                    entry = selected[row["id"]]
                    data.check(
                        entry["split"] == split
                        and row["source"] == entry["source"]
                        and archive.read(row["source"] + ".png")
                        == pages[row["source"]],
                        "Wire and CPU sources differ",
                    )
                    arm = row["arms"]["masked"]
                    expected[row["id"]] = (arm, archive.read(arm["png"] + ".png"))
    data.check(set(expected) == set(selected), "Incomplete CPU panel")
    return cases, pages, expected, other_energy


def check_answer(gpu, raw, cpu, cpu_raw):
    data.check(
        data.digest(raw) == gpu["png"]
        and ink.read_answer(raw) == gpu["text"]
        and gpu["length"] == len(gpu["text"].split())
        and gpu["stop"] in ("eos", "no_eos"),
        "Inconsistent GPU output",
    )
    trace = gpu["trace"]
    ref = cpu["trace"]

    def choices(t):
        return [(s["committed"], s["addresses"]) for s in t["stages"]]

    same_choices = (
        trace["count"] == ref["count"]
        and trace["inserted_source_surfaces"] == ref["inserted_source_surfaces"]
        and choices(trace) == choices(ref)
    )
    drift = None
    if same_choices:
        drift = max(
            (
                abs(a - b)
                for s, t in zip(trace["stages"], ref["stages"], strict=True)
                for a, b in zip(s["p"], t["p"], strict=True)
            ),
            default=0.0,
        )
    pixels = raw == cpu_raw
    stop = gpu["stop"] == cpu["stop"]
    return dict(
        pixels=pixels,
        stop=stop,
        text=gpu["text"] == cpu["text"],
        length=gpu["length"] == cpu["length"],
        score_transfer=pixels and stop,
        same_commitments=same_choices,
        max_aligned_probability_difference=drift,
        cpu_png=cpu["png"],
        cpu_stop=cpu["stop"],
    )


def board_interval(start, end, physical_uuid):
    interval = difference(start, end)
    if interval.get("joules") is not None and interval.get("device") != physical_uuid:
        return dict(
            interval, joules=None, reason="Meter UUID differs from the assigned GPU"
        )
    return interval


def same_board_ratio(native_energy, other, physical_uuid, completed):
    if not completed or not other.get("server_context_completed") or not physical_uuid:
        return None
    if (
        native_energy.get("device") != physical_uuid
        or other.get("device") != physical_uuid
        or not native_energy.get("joules")
        or other.get("joules") is None
    ):
        return None
    return other["joules"] / native_energy["joules"]


def resources():
    group = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("0::")[-1].lstrip("/")
    limits = {
        k: (group / k).read_text().strip()
        for k in ("cpu.max", "memory.max", "memory.swap.max")
    }
    quota, period = limits["cpu.max"].split()
    data.check(
        0 < len(os.sched_getaffinity(0)) <= 2
        and quota != "max"
        and int(quota) <= 2 * int(period)
        and limits["memory.max"] != "max"
        and int(limits["memory.max"]) <= 4 * 2**30
        and limits["memory.swap.max"] == "0"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
        "Expected GPU0, at most two CPUs, 4 GiB host and zero swap",
    )
    return group, limits


def run(native_sha, qwen_sha):
    admission_ns = monotonic_ns()
    group, limits = resources()
    reason, before = qwen.availability()
    if reason:
        raise RuntimeError(reason)
    with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases, pages, expected, other_energy = input_material(native_sha, qwen_sha)
        data.check(not PUBLIC.exists(), "Serving release already exists")
        physical_uuid = qwen.command(
            "nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"
        ).strip()
        if not physical_uuid:
            raise RuntimeError("Cannot identify physical GPU0")
        WORK.mkdir(exist_ok=True, parents=True)
        stage = WORK / "service"
        stage.mkdir()
        write(stage / "inputs.json", cases)
        for key, png in pages.items():
            (stage / (key + ".png")).write_bytes(png)
        env = os.environ | {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": physical_uuid,
        }
        # Resolve device and load torch only in the cold child.
        cmd = [
            str(ROOT / "scripts/with_ilm_gpu"),
            sys.executable,
            "-u",
            "-m",
            "scripts.derivative_gpu_worker",
            str(stage),
        ]
        first = snapshot()
        start = monotonic_ns()
        # Keep time within the service cap to save a failed or partial prefix.
        timeout = max(1.0, 265.0 - (start - admission_ns) / 1e9)
        try:
            returncode = subprocess.run(cmd, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            returncode = 124
        finish = monotonic_ns()
        last = snapshot()
        write(
            WORK / "service_end.json",
            dict(start=start, finish=finish, ret=returncode, first=first, last=last),
        )
        output = stage / "outputs"
        mid = (
            read(output / "first_counter.json")
            if (output / "first_counter.json").exists()
            else None
        )
        energy = board_interval(first, last, physical_uuid)
        answers = []
        result_pixels = {}
        for i, case in enumerate(cases):
            path = output / (str(i) + ".json")
            if not path.exists():
                break
            row = read(path)
            data.check(
                all(row[k] == v for k, v in case.items()), "Detached GPU response"
            )
            raw = (output / (row["png"] + ".png")).read_bytes()
            result_pixels[row["png"]] = raw
            answers.append(
                dict(row, parity=check_answer(row, raw, *expected[case["id"]]))
            )
        completed = returncode == 0 and len(answers) == 48
        agreements = {}
        for split in data.SPLITS:
            rows = [r for r in answers if r["split"] == split]
            agreements[split] = dict(
                completed=len(rows),
                eligible=24,
                exact_png_stop=sum(r["parity"]["score_transfer"] for r in rows),
            )

        def elapsed(t):
            return (t - start) / 1e9

        unit = data.QWEN / "unit.json"
        bindings = [
            PROTOCOL,
            Path(__file__).resolve(),
            ROOT / "scripts/derivative_gpu_worker.py",
            ROOT / "scripts/write_gpu_derivative.py",
            ROOT / "ilm/derivative_mask_writer.py",
            ROOT / "ilm/derivative_ink.py",
            ROOT / "scripts/with_ilm_gpu",
            ROOT / "scripts/observe_derivative_board_energy.py",
            ROOT / "scripts/measure_writer_energy.py",
            ROOT / "scripts/queue_derivative_qwen.py",
            ROOT / "scripts/queue_derivative_gpu_serving.py",
            ROOT / "scripts/etym/affix_definition_data.py",
            ROOT / "models/derivative_mask_writer/fit.json",
            data.NATIVE / "freeze.json",
            data.QWEN / "freeze.json",
            data.QWEN / "cost.json",
            data.QWEN / "board_energy.json",
            unit,
            data.QWEN / "requests.json",
            data.QWEN / "requests.zip",
            data.RESERVATION,
        ]
        qcost = read(data.QWEN / "cost.json")
        for case, old in zip(cases, qcost["cases"], strict=True):
            data.check(
                (case["id"], case["split"]) == (old["id"], old["split"]),
                "Qwen cost order differs",
            )
        for row, old in zip(answers, qcost["cases"]):
            row["qwen_http_seconds"] = old["http_seconds"]
            row["qwen_stop"] = old["stop"]
        result = dict(
            bindings={str(p.relative_to(ROOT)): data.sha(p) for p in bindings},
            completed=completed,
            returncode=returncode,
            expected=48,
            completed_cases=len(answers),
            parity=agreements,
            all_scores_transfer=completed
            and all(r["parity"]["score_transfer"] for r in answers),
            mismatch_ids=[
                r["id"] for r in answers if not r["parity"]["score_transfer"]
            ],
            missing_ids=[r["id"] for r in cases[len(answers) :]],
            physical_uuid=physical_uuid,
            service_seconds=elapsed(finish),
            cold_to_first_seconds=elapsed(answers[0]["end_ns"]) if answers else None,
            cold_to_final_seconds=elapsed(answers[-1]["end_ns"]) if completed else None,
            summed_request_seconds=sum(r["seconds"] for r in answers),
            device=read(output / "device.json")
            if (output / "device.json").exists()
            else None,
            cuda_memory=read(output / "peak.json")
            if (output / "peak.json").exists()
            else None,
            counters=dict(start=first, after_first=mid, after_teardown=last),
            cold_board=board_interval(first, mid, physical_uuid) if mid else None,
            total_board=energy,
            after_first_board=board_interval(mid, last, physical_uuid) if mid else None,
            qwen_total_board_joules=other_energy.get("joules"),
            meter_scope="Entire physical GPU0 including concurrent load and idle power; CPU package energy unavailable.",
            timing_scope="Cold worker startup through last encoded PNG and synchronized stop. Total also includes trace writes and process exit; the intermediate counter read lies between the first and second requests.",
            qwen_service_seconds=qcost["resources"]["server_seconds"],
            qwen_over_native_board_energy_ratio=same_board_ratio(
                energy, other_energy, physical_uuid, completed
            ),
            cpu_package_joules=None,
            workstation=before,
            cgroup=limits
            | {
                k: (group / k).read_text().strip()
                for k in ("memory.peak", "memory.swap.peak", "cpu.stat")
            },
        )
        with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
            folder = Path(tmp) / "release"
            folder.mkdir()
            with ZipFile(folder / "pixels.zip", "w", ZIP_DEFLATED) as archive:
                for key, png in (pages | result_pixels).items():
                    archive.writestr(key + ".png", png)
            ledger = b"".join(
                (json.dumps(r, allow_nan=False) + "\n").encode() for r in answers
            )
            (folder / "cases.jsonl.gz").write_bytes(gzip.compress(ledger, mtime=0))
            result["files"] = {
                name: data.sha(folder / name)
                for name in ("pixels.zip", "cases.jsonl.gz")
            }
            write(folder / "result.json", result)
            folder.rename(PUBLIC)
        print(data.sha(PUBLIC / "result.json"), flush=True)
        if not completed:
            raise RuntimeError("Incomplete GPU replay recorded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha", required=True)
    parser.add_argument("--qwen-sha", required=True)
    args = parser.parse_args()
    run(args.native_sha, args.qwen_sha)
