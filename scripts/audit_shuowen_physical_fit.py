"""Scalar, lossless verification of the released MED tile law on original FIT ink."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import gzip
import json
import math
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

import numpy as np
from PIL import Image

from ilm.seal_gloss_ink import Ink


ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"
FIT_SHA = "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3"
PARENT = ROOT / "models/shuowen_context_reader/fit.json"
PARENT_SHA = "eb10ea69b055152a88151b9dcec25b1dcf2ed602bf91b6f5707cfa1645ed20d5"
MODEL = ROOT / "models/shuowen_physical_escape"


def digest(raw):
    return sha256(raw).hexdigest()


def prefix_parameters(data, i):
    y, x = divmod(i, 32)
    left = data[i-1] if x else 0
    above = data[i-32] if y else 0
    corner = data[i-33] if x and y else 0
    prediction = sorted((left, above, left + above - corner))[1]
    cell = (y//8, x//8, left//64, above//64, min(3, abs(left-above)//32))
    index = 0
    for digit in cell:
        index = 4*index + digit
    return index, prediction


def scalar_events(raw):
    if len(raw) != 1024:
        raise ValueError("Expected one complete native ink tile")
    for i in range(1, 1024):
        ctx, pred = prefix_parameters(raw, i)
        yield ctx, (raw[i] - pred) % 256


def decode(first, events):
    restored = bytearray([first])
    for i, (ctx, delta) in enumerate(events, 1):
        causal_ctx, pred = prefix_parameters(restored, i)
        assert causal_ctx == ctx
        restored.append((pred + delta) % 256)
    return bytes(restored)


def native_cells(ink, spelling):
    with Image.open(BytesIO(ink.render(spelling))) as image:
        assert image.mode == "L" and image.size == (32*len(spelling), 32)
        gray = np.asarray(image)
        return [(255 - gray[:, i:i+32]).tobytes() for i in range(0, image.width, 32)]


def run(fit_pin):
    assert len(os.sched_getaffinity(0)) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    fit_raw = (MODEL / "fit.json").read_bytes()
    assert digest(fit_raw) == fit_pin
    meta = json.loads(fit_raw)
    assert meta["files"]["prior.npz"] == "a84d81d19cf925564361fde4c62bb3fec408da22848a1cdd264e4742bb87cad2"
    for name, pin in meta["files"].items():
        assert digest((MODEL / name).read_bytes()) == pin
    assert digest(FIT.read_bytes()) == FIT_SHA and digest(PARENT.read_bytes()) == PARENT_SHA
    original_bindings = json.loads(PARENT.read_bytes())["bindings"]
    ink = Ink.load(expected_sha256=original_bindings["models/seal_gloss_ink/manifest.json"])
    with gzip.open(FIT, "rt") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == len({r["id"] for r in rows}) == 5626 and all(r["split"] == "fit" for r in rows)
    frequencies = Counter()
    for row in rows:
        assert row["gloss"].endswith("也") and len(row["gloss"]) > 1
        frequencies.update(ink.keys[c] for c in row["gloss"][:-1])
    keys = sorted(frequencies)
    local = [[0]*256 for _ in range(1024)]
    global_counts = [0]*256
    for key, repeats in frequencies.items():
        raw = ink.palette[key]
        assert digest(raw) == key
        for ctx, delta in scalar_events(raw):
            local[ctx][delta] += repeats
            global_counts[delta] += repeats
    with np.load(MODEL / "prior.npz", allow_pickle=False) as stored:
        assert np.array_equal(local, stored["local_counts"])
        assert np.array_equal(global_counts, stored["global_counts"])
        fitted_bits = stored["fitted_image_bits"].copy()
    assert len(keys) == len(fitted_bits) == 2967
    assert sum(global_counts) == frequencies.total()*1023
    # Exact global half-counts and positive local backoff, scaled to integer numerators.
    global_num = [2*n + 1 for n in global_counts]
    gden = 2*sum(global_counts) + 256
    assert all(global_num) and sum(global_num) == gden
    den = [(sum(row)+16)*gden for row in local]
    num = [[n*gden + 16*g for n,g in zip(row, global_num)] for row in local]
    assert all(min(row) > 0 and sum(row) == d for row, d in zip(num, den))

    from ilm.shuowen_physical_escape import Model, events as deployed_events
    model = Model.load()
    expected_costs = np.log2(np.asarray(den)[:, None] / np.asarray(num))
    matrix_error = float(np.abs(expected_costs - model.residual_bits).max())
    assert matrix_error < 1e-10
    observed = []
    max_site_error = 0.
    max_tile_error = 0.
    max_fitted_error = 0.
    key_index = {key: i for i, key in enumerate(keys)}

    def check(raw):
        nonlocal max_tile_error, max_site_error
        stream = list(scalar_events(raw))
        assert decode(raw[0], stream) == raw
        ctx, delta = deployed_events(raw)
        assert np.array_equal(ctx, [c for c, _ in stream]) and np.array_equal(delta, [d for _, d in stream])
        costs = [math.log2(den[c]/num[c][d]) for c,d in stream]
        site_error = float(np.max(np.abs(model.residual_bits[ctx, delta] - costs)))
        scalar = 8 + math.fsum(costs)
        deployed = float(model.image_bits(raw))
        assert math.isfinite(deployed) and scalar >= 8 and site_error < 1e-10 and abs(deployed-scalar) < 1e-9
        max_tile_error = max(max_tile_error, abs(deployed-scalar))
        max_site_error = max(max_site_error, site_error)
        return scalar, deployed

    for row in rows[:16]:
        native = native_cells(ink, row["gloss"])
        assert [digest(tile) for tile in native] == [ink.keys[c] for c in row["gloss"]]
        positions = []
        for tile in native[:-1]:
            key = digest(tile)
            assert tile == ink.palette[key]
            scalar, deployed = check(tile)
            fitted_error = abs(float(fitted_bits[key_index[key]]) - scalar)
            assert fitted_error < 1e-9
            max_fitted_error = max(max_fitted_error, fitted_error)
            positions.append(dict(key=key, scalar_bits=scalar, runtime_bits=deployed))
        observed.append(dict(id=row["id"], positions=positions))
    patterns = {
        "blank": bytes(1024), "solid": bytes([255])*1024,
        "wrap_and_borders": bytes((17*y + 61*x + x*y) % 256 for y in range(32) for x in range(32)),
    }
    synthetic = {name: dict(key=digest(raw), scalar_bits=check(raw)[0]) for name, raw in patterns.items()}
    paths = ("scripts/audit_shuowen_physical_fit.py", "ilm/shuowen_physical_escape.py",
             "formal/ilm_theory/IlmTheory/PhysicalTileLaw.lean", "formal/ilm_theory/IlmTheory/RasterEscape.lean",
             "references/shuowen_pixel_audit_protocol.md")
    return dict(fit_sha256=fit_pin, files=meta["files"], parent_fit_sha256=PARENT_SHA, roster_sha256=FIT_SHA,
                source_sha256={p:digest((ROOT/p).read_bytes()) for p in paths}, openings=len(rows),
                unique_physical_keys=len(keys), body_positions=frequencies.total(), byte_updates=sum(global_counts),
                local_rows=len(local), observed_local_rows=sum(bool(sum(row)) for row in local),
                all_integer_counts_equal=True, normalized_positive_rows=len(num),
                min_conditional_probability=min(min(row)/d for row,d in zip(num,den)),
                max_residual_table_error_bits=matrix_error, max_site_error_bits=max_site_error,
                max_tile_error_bits=max_tile_error, max_cached_tile_error_bits=max_fitted_error,
                observed=observed, synthetic=synthetic, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                cpu=sorted(os.sched_getaffinity(0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.fit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
