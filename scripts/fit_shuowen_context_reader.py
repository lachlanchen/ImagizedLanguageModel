"""Build the registered seal-plus-quotation glyph model on the inherited FIT families."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from ilm.seal_gloss_ink import Ink
from ilm.seal_radical_posterior import Eye
from ilm.shuowen_context_reader import MODES, Model, build_counts, context_cells
from scripts.etym import shuowen_usage_data as data


MODEL = Path("models/shuowen_context_reader")
DATA = Path("references/evidence/shuowen_usage_data")
INHERITED = Path("models/seal_radical_writer")
PINS = {
    "scripts/etym/shuowen_usage_data.py": "dc61b7ac8838345fca34e0b6f021b637defdb0184067df40dc8a4fcf9c0430f2",
    str(DATA / "preparation.json"): "55e4002c9622b7109d8a0ed2d3ba367759e34e8908829f30ced46955a7eaa2a1",
    "references/evidence/shuowen_context_assessment/reservation.json":
        "3bd23b70efda1ca920851125e733281cdc5913b514feb5d6ab8de466178ed38d",
    "references/shuowen_context_assessment_protocol.md": "d08a87aa46e8a3f251fc3819d504c5c6ff9796fe9f3dda88c855590ac199d107",
    "references/shuowen_context_count_protocol.md": "6d6db9db57381aec617dbf3ba5bdf8f9724a54455e91fd23bb26933b19d820ec",
    "models/seal_radical_writer/fit.json": "af2b4d10d64bf4df46ff68de31f169893a96286cffcdb50f45c71af30592ed0b",
    "models/seal_radical_eye/fit.json": "6d037d778d930a43c09f139e6cb4532f5efbc29110ff869eae7ff365058ef699",
    "models/seal_gloss_ink/manifest.json": "dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae",
}


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encoded(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def verify(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def main():
    started, cpu = perf_counter(), process_time()
    if MODEL.exists():
        raise FileExistsError(MODEL)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    limits = {k: (cg / k).read_text().strip() for k in ("cpu.max", "memory.max", "memory.swap.max")}
    cpus = sorted(os.sched_getaffinity(0))
    verify(len(cpus) == 1 and int(limits["memory.max"]) <= 2**31 and limits["memory.swap.max"] == "0", limits)
    quota, period = limits["cpu.max"].split()
    verify(int(quota) <= int(period) and not os.environ.get("CUDA_VISIBLE_DEVICES"), limits)
    pins = dict(PINS)
    for seal in ("models/seal_radical_writer/fit.json", "models/seal_radical_eye/fit.json",
                 "models/seal_gloss_ink/manifest.json", str(DATA / "preparation.json")):
        verify(digest(seal) == pins[seal], seal)
        files = json.loads(Path(seal).read_bytes())["files"]
        names = ("fit.jsonl.gz", "contexts.zip") if Path(seal).parent == DATA else files
        pins.update({str(Path(seal).parent / n): files[n] for n in names})
    for path in ("references/shuowen_context_reader_protocol.md",
                 "ilm/seal_gloss_ink.py", "ilm/seal_radical_posterior.py", "ilm/seal_gloss.py",
                 "ilm/seal_gloss_numpy.py", "ilm/shuowen_context_reader.py", "scripts/fit_shuowen_context_reader.py",
                 "models/seal_gloss_reader/encoder.safetensors", "tests/test_shuowen_context_reader.py"):
        pins[path] = digest(path)
    for path, expected in pins.items():
        verify(digest(path) == expected, path)
    ink = Ink.load(expected_sha256=pins["models/seal_gloss_ink/manifest.json"])
    with gzip.open(INHERITED / "clauses.json.gz", "rt") as f:
        original = json.load(f)
    first_two, fit_groups, source_keys = [], set(), set()
    def quotes():
        for row in data.train():
            if len(first_two) < 2:
                first_two.append(row)
            verify(row["group"] not in fit_groups and row["split"] == "fit", row["id"])
            fit_groups.add(row["group"])
            if row["context_png"] is not None:
                physical = context_cells(row["context_png"])
                expected = [None if k == data.MASK_KEY else k for k in data.read_context(row["context_png"])]
                verify(physical == expected, row["id"])
                source_keys.update(k for k in physical if k is not None)
            yield row
    counts = build_counts(original, quotes(), ink)
    verify(len(original) == 5626 and len(fit_groups) == 345, "different enrollment")
    reader = Model(counts, ink, Eye.load())
    with TemporaryDirectory(dir=MODEL.parent) as tmp:
        root = Path(tmp) / MODEL.name
        root.mkdir()
        raw = gzip.compress(encoded(counts), mtime=0)
        (root / "counts.json.gz").write_bytes(raw)
        fit = dict(format="shuowen-context-glyph-counts-v1", bindings=pins, files={"counts.json.gz":sha256(raw).hexdigest()},
                   counts=dict(entries=len(original), body_events=sum(len(r["gloss"])-1 for r in original),
                               body_keys=len(reader.keys), distinct_lengths=len(reader.lengths),
                               max_body_length=max(reader.lengths), radicals=len(reader.radicals),
                               features=len(counts["features"]), source_keys=len(source_keys),
                               shared_source_body_keys=len(source_keys.intersection(reader.keys)),
                               aliases={k:v for k,v in counts["readings"].items() if len(v)>1},
                               missing_target_positions=0, **counts["quote_counts"]))
        receipt = root / "fit.json"
        receipt.write_bytes(encoded(fit))
        restored = Model.load(root)
        first, second = first_two
        audit = {}
        for mode in MODES:
            quote = second if mode == "exchanged" else first
            state = reader.features(first["jpeg"], quote["context_png"], mode)
            serialized = json.loads(encoded(state))
            verify(restored.features(first["jpeg"], quote["context_png"], mode) == serialized, mode)
            answer = reader.free(state)
            verify(restored.free(serialized) == answer, mode)
            verify(restored.score(serialized, answer["body_keys"]) == answer["bits"], mode)
            gold = [ink.keys[c] for c in first["gloss"][:-1]]
            reference = restored.score_details(serialized, gold)
            deviation = float(np.max(np.abs(restored._empirical(serialized).sum(axis=1) - 1)))
            verify(deviation < 1e-12 and np.isfinite(reference["bits"]), mode)
            audit[mode] = dict(state_sha256=sha256(encoded(state)).hexdigest(),
                               png_sha256=sha256(answer["png"]).hexdigest(), gloss=answer["gloss"],
                               free_bits=answer["bits"], target_bits=reference["bits"], empirical_norm_error=deviation,
                               quote_id=quote["id"] if mode != "image" else None)
        fit.update(fit_probe=dict(id=first["id"], source=first["source"], arms=audit),
                   resources=dict(cpu=cpus, limits=limits, cpu_seconds=process_time()-cpu,
                                  wall_seconds=perf_counter()-started, peak_bytes=int((cg/"memory.peak").read_text())))
        receipt.write_bytes(encoded(fit))
        verify(digest(root/"counts.json.gz") == fit["files"]["counts.json.gz"], "changed model")
        root.rename(MODEL)
    print(digest(MODEL/"fit.json"), fit["counts"], fit["resources"])


if __name__ == "__main__":
    main()
