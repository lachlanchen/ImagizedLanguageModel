"""Read the published frames, check their addresses, and compare storage costs."""

import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

from ilm.spatial_ink import SpatialInk
from scripts.duan_ink import STATE

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/duan_spatial_ink"


def scalar_bits(raw, frequencies):
    def quantize(value):
        return int(value > 0) + int(value > 127) + int(value > 254)

    bits = 0.0
    for i, value in enumerate(raw):
        y, x = divmod(i, 32)
        left = quantize(raw[i - 1]) if x else 4
        above = quantize(raw[i - 32]) if y else 4
        corner = quantize(raw[i - 33]) if x and y else 4
        row = 25 * left + 5 * above + corner
        bits -= math.log2(frequencies[row][value] / 65536)
    return bits


def main():
    result = json.loads((PUBLIC / "result.json").read_text())
    wire = (PUBLIC / "tiles.bin").read_bytes()
    if sha256(wire).hexdigest() != result["distinct_wire_sha256"]:
        raise ValueError("Encoded frames have changed")
    if sha256(STATE.read_bytes()).hexdigest() != result["byte_model_sha256"]:
        raise ValueError("Physical model has changed")
    with np.load(STATE, allow_pickle=False) as state:
        model = SpatialInk(state["frequencies"])
    frequencies = model.frequencies.tolist()
    offset = 0
    plain_zlib = 0
    standalone_png = 0
    raw_frames = []
    worst = 0.0
    with gzip.open(PUBLIC / "tiles.jsonl.gz", "rt") as ledger:
        for row in map(json.loads, ledger):
            if row["offset"] != offset:
                raise ValueError("Noncontiguous frame")
            frame = wire[offset : offset + row["frame_bytes"]]
            offset += len(frame)
            raw = model.decode(frame)
            if sha256(raw).hexdigest() != row["tile"]:
                raise ValueError("Restored ink differs")
            worst = max(
                worst, abs(scalar_bits(raw, frequencies) - row["spatial_raw_bits"])
            )
            raw_frames.append(raw)
            plain_zlib += len(zlib.compress(raw))
            image = Image.frombytes("L", (32, 32), bytes(255 - x for x in raw))
            output = BytesIO()
            image.save(output, "PNG")
            standalone_png += output.tell()
    if (
        offset != len(wire)
        or worst > 1e-8
        or len(raw_frames) != result["distinct_unseen"]
    ):
        raise ValueError("Frame or scalar probability recount failed")
    print(
        json.dumps(
            dict(
                verified_forms=len(raw_frames),
                spatial_frame_bytes=offset,
                additional_model_bytes=STATE.stat().st_size,
                separate_zlib_bytes=plain_zlib,
                separate_png_bytes=standalone_png,
                concatenated_zlib_bytes=len(zlib.compress(b"".join(raw_frames))),
                zlib_version=zlib.ZLIB_RUNTIME_VERSION,
                max_abs_scalar_bits_difference=worst,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
