"""Fresh serving process. Its manifest contains only ordered IDs and source PNG hashes."""

import argparse
from hashlib import sha256
import json
import resource
from pathlib import Path
from time import monotonic_ns

import torch

from scripts.observe_derivative_board_energy import snapshot
from scripts.write_gpu_derivative import configure, DeviceWriter


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temp.replace(path)


def serve(staged):
    configure()
    entries = json.loads((staged / "inputs.json").read_bytes())
    restore_start = monotonic_ns()
    writer = DeviceWriter.load()
    torch.cuda.synchronize(0)
    restore_end = monotonic_ns()
    prop = torch.cuda.get_device_properties(0)
    path = staged / "outputs"
    path.mkdir()
    write(
        path / "device.json",
        dict(
            name=prop.name,
            uuid=str(getattr(prop, "uuid", "")),
            torch=torch.__version__,
            cuda_runtime=torch.version.cuda,
            restore_seconds=(restore_end - restore_start) / 1e9,
        ),
    )
    for i, entry in enumerate(entries):
        start = monotonic_ns()
        png = (staged / (entry["source"] + ".png")).read_bytes()
        answer = writer.predict(png)
        torch.cuda.synchronize(0)
        end = monotonic_ns()
        if i == 0:
            write(path / "first_counter.json", snapshot())
        raw = answer.pop("png")
        digest = sha256(raw).hexdigest()
        (path / (digest + ".png")).write_bytes(raw)
        write(
            path / (str(i) + ".json"),
            dict(
                **entry,
                **answer,
                png=digest,
                start_ns=start,
                end_ns=end,
                seconds=(end - start) / 1e9,
            ),
        )
    write(
        path / "peak.json",
        dict(
            process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    serve(parser.parse_args().stage)
