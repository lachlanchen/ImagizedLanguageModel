"""Optional cumulative GPU0 energy reads bracketing the pictured Qwen service."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from scripts.measure_writer_energy import consumed

ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    begin = monotonic_ns()
    utc = datetime.now(timezone.utc).isoformat()
    try:
        # Match the loaded driver only in the short-lived reader subprocess.
        proc = subprocess.run(
            [
                str(ROOT / "scripts/with_ilm_gpu"),
                sys.executable,
                "-m",
                "scripts.measure_writer_energy",
                "--gpu",
                "0",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode:
            detail = proc.stderr.strip().splitlines()
            raise ValueError(
                detail[-1] if detail else f"counter process exit {proc.returncode}"
            )
        result = json.loads(proc.stdout)
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("uuid"), str)
            or not result["uuid"]
            or not isinstance(result.get("millijoules"), int)
            or isinstance(result["millijoules"], bool)
            or result["millijoules"] < 0
        ):
            raise ValueError("Invalid NVML device or millijoule count")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result = dict(error=f"{type(exc).__name__}: {exc}")
    return dict(
        result,
        utc_read_start=utc,
        monotonic_start_ns=begin,
        monotonic_end_ns=monotonic_ns(),
    )


def difference(start, end):
    try:
        delta = consumed(start, end)
    except (ValueError, KeyError, TypeError) as exc:
        delta = dict(joules=None, reason=str(exc))
    return dict(
        delta,
        interval_min_seconds=(end["monotonic_start_ns"] - start["monotonic_end_ns"])
        / 1e9,
        interval_max_seconds=(end["monotonic_end_ns"] - start["monotonic_start_ns"])
        / 1e9,
    )


@contextmanager
def observe(path):
    start = snapshot()
    completed = False
    try:
        yield
        completed = True
    finally:
        end = snapshot()
        report = dict(
            device_index=0,
            counter="nvmlDeviceGetTotalEnergyConsumption",
            counter_unit="mJ",
            scope="Entire physical GPU0 on a shared workstation, including idle power and other activity during the service interval.",
            interval="Immediately before entering the private server context through exit after the final response and server shutdown.",
            cpu_package_joules=None,
            cpu_package_reason="RAPL is root-only on this workstation.",
            server_context_completed=completed,
            start=start,
            end=end,
            **difference(start, end),
        )
        try:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            temp.replace(path)
        except OSError as exc:
            print(
                f"Optional GPU0 energy receipt unavailable: {exc}",
                file=sys.stderr,
                flush=True,
            )
