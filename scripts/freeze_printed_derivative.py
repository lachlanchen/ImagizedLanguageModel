"""Freeze four input-only readings for the original book crops in an authenticated reservation."""

import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.etym import affix_definition_data as records

ROOT = records.ROOT
SOURCE = records.PUBLIC.with_name("printed_derivative_heads")
ASSESS = records.PUBLIC.with_name("printed_head_assessment")
OUT = records.PUBLIC.with_name("printed_head_reading")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def run(preparation_sha, reservation_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    records.read(SOURCE / "preparation.json", preparation_sha)
    reservation = records.read(ASSESS / "reservation.json", reservation_sha)
    records.check(reservation["preparation_sha256"] == preparation_sha, "Wrong source release")
    observations = ASSESS / "observations.jsonl.gz"
    keys = list(dict.fromkeys(r["source"] for r in records.records(observations, reservation["rows_sha256"])))
    import cv2
    import numpy as np
    import torch
    import PIL
    from ilm import derivative_ink as ink
    from ilm import printed_derivative as product
    from scripts.etym import printed_derivative_heads as sources

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    before = perf_counter()
    reader = product.Reader.load()
    load_seconds = perf_counter() - before
    paths = [Path(__file__).resolve(), SOURCE / "preparation.json", ASSESS / "reservation.json", observations,
             product.OPTICS, product.MORPH / "fit.json", Path(sources.__file__).resolve()]
    for name in ("references/printed_derivative_reading_protocol.md","references/printed_head_assessment_protocol.md",
                 "references/evidence/dictionary_parts_v1/scan_reader.json","ilm/printed_derivative.py",
                 "ilm/pictured_head_analysis.py","ilm/derivative_ink.py","ilm/ctc_mass_certificate.py",
                 "ilm/visual_lm/word_strip.py","scripts/define_from_scan.py"):
        paths.append(ROOT / name)
    fit = records.read(product.MORPH / "fit.json", product.MORPH_SHA)
    paths.extend(product.MORPH / name for name in fit["files"])
    bindings = {str(p.relative_to(ROOT)): records.sha(p) for p in paths}
    rows = []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        weight_data = {}
        for key in keys:
            raw = sources.png(key)
            records.check(records.digest(raw) == key, "Changed private crop")
            before = perf_counter()
            weights, greedy = reader.frames(raw)
            optical = perf_counter()-before
            arms, certificate = reader.decisions(weights, greedy)
            seconds = perf_counter()-before
            for result in arms.values():
                result["canonical_head_png"] = records.digest(ink.answer(result["head"]))
            little = weights.astype("<f8", copy=False)
            rows.append(dict(id=key, source=key, arms=arms, certificate=certificate,
                             frame_weights_sha256=records.digest(little.tobytes()),
                             optical_seconds=optical, all_arm_seconds=seconds))
            weight_data[key] = little
        name = "emissions.jsonl.gz"
        (stage / name).write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        # The saved optical distributions contain no source images or dictionary prose.
        np.savez_compressed(stage / "frame_weights.npz", **weight_data)
        files = {p.name: records.sha(p) for p in stage.iterdir()}
        counts = dict(crops=len(rows), certified_spelling=sum(r["certificate"]["head_choice"]["certified"] for r in rows),
                      certified_pair=sum(r["certificate"]["pair_choice"]["certified"] for r in rows))
        seal = dict(files=files, bindings=bindings, preparation_sha256=preparation_sha,
                    reservation_sha256=reservation_sha, counts=counts, load_seconds=load_seconds,
                    all_arm_seconds=sum(r["all_arm_seconds"] for r in rows),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cpu_affinity=sorted(os.sched_getaffinity(0)),
                    versions=dict(torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__),
                    exact_probability="Independent frame choices proportional to the saved binary64 weights; exact integer sums.")
        for p in paths:
            records.check(records.sha(p) == bindings[str(p.relative_to(ROOT))], "Binding changed during reading")
        with np.load(stage / "frame_weights.npz", allow_pickle=False) as saved:
            records.check(saved.files == keys, "Changed frame archive order")
            for r in rows:
                prob = saved[r["id"]]
                records.check(prob.shape == (48,27) and records.digest(prob.tobytes()) == r["frame_weights_sha256"],
                              "Changed optical frame evidence")
        (stage / "freeze.json").write_bytes(encode(seal))
        stage.rename(OUT)
    return records.sha(OUT / "freeze.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation-sha", required=True)
    p.add_argument("--reservation-sha", required=True)
    a = p.parse_args()
    with (ROOT / "artifacts/printed_head_reading.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(run(a.preparation_sha, a.reservation_sha), flush=True)
