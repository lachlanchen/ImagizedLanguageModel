"""Reproduce lexical parity, separate-process deployment and one-core seal reader timing."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence"
NATIVE = EVID / "shuowen_seal_gloss"
RESERVATION = EVID / "seal_gloss_qwen/reservation.json"
MODEL = ROOT / "models/seal_gloss_reader"
FIT = "7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881"
FREEZE = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
PANEL = "a452c33368392d8b4a04c3666acec38e975696642b12d064642e1b113ab81a0e"
FIELDS = ("head", "gloss", "xu_id", "text", "ref", "visual_head")
BACKENDS = ("numpy", "torch")


def digest(raw):
    return sha256(raw).hexdigest()


def file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def authenticate(path, expected):
    check(file_sha(path) == expected, str(path))
    return json.loads(path.read_bytes())


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode()


def sources():
    seal = authenticate(NATIVE / "freeze.json", FREEZE)
    for folder, key in ((ROOT, "bindings"), (NATIVE, "files")):
        for name, pin in seal[key].items():
            check(file_sha(folder / name) == pin, name)
    collection = {}
    for split in ("dev", "test"):
        with ZipFile(NATIVE / f"{split}.pixels.zip") as z, gzip.open(
            NATIVE / f"{split}.emissions.jsonl.gz"
        ) as f:
            for line in f:
                row = json.loads(line)
                raw = z.read(row["source"] + ".jpg")
                check(
                    digest(raw) == row["source"] and row["id"] not in collection,
                    "Source mismatch",
                )
                collection[row["id"]] = (
                    raw,
                    {k: row["arms"]["open_learned"][k] for k in FIELDS},
                    dict(
                        id=row["id"],
                        source=row["source"],
                        group=row["group"],
                        split=split,
                    ),
                )
    roster = authenticate(RESERVATION, PANEL)["cases"]
    chosen = [collection[r["id"]] for r in roster]
    check(
        all(
            all(r[k] == v for k, v in meta.items())
            for r, (_, _, meta) in zip(roster, chosen)
        )
        and len(collection) == 1386
        and len({r["group"] for r in roster}) == 48
        and len(chosen) == 48,
        "Panel mismatch",
    )
    return collection, chosen


def cold_cli(mode, paths, examples, tmp):
    rss_path = tmp / "rss"
    start = perf_counter()
    p = subprocess.run(
        [
            "/usr/bin/time",
            "-f",
            "%M",
            "-o",
            str(rss_path),
            sys.executable,
            "-m",
            "scripts.read_seal_batch",
            "--backend",
            mode,
            *paths,
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        timeout=65,
    )
    seconds = perf_counter() - start
    answers = [json.loads(line) for line in p.stdout.splitlines()]
    check(len(answers) == len(examples), "Different cold row count")
    equal = sum(row == expected for row, (_, expected, _) in zip(answers, examples))
    return dict(
        seconds=seconds,
        peak_rss_kib=int(rss_path.read_text()),
        equal=equal,
        rows=len(answers),
        stdout_sha256=digest(p.stdout),
    )


def footprint(mode, example_path):
    """Run in a separate interpreter. Capture modules and mapped files after a real lookup."""
    import importlib.metadata as metadata
    from scripts.read_seal_batch import load_reader

    initial = set(sys.modules)
    reader = load_reader(mode, MODEL)
    reader.read(Path(example_path).read_bytes())
    modules = tuple(sys.modules.items())
    code = {"scripts/read_seal_batch.py"}
    roots = set()
    imported = set()
    for name, module in modules:
        fn = getattr(module, "__file__", None)
        if not fn:
            continue
        path = Path(fn).resolve()
        if (
            path.is_relative_to(ROOT)
            and path.is_file()
            and name.startswith(("scripts.", "ilm"))
        ):
            code.add(str(path.relative_to(ROOT)))
        if "site-packages" in path.parts:
            top = name.split(".")[0]
            if name not in initial:
                roots.add(top)
            imported.add(top)
    check(("torch" in imported) == (mode == "torch"), "Unexpected Torch import")
    mapping = metadata.packages_distributions()
    packages = {}
    for pkg in sorted({pkg for root in roots for pkg in mapping.get(root, ())}):
        dist = metadata.distribution(pkg)
        size = 0
        for item in dist.files or ():
            path = dist.locate_file(item)
            if path.is_file():
                size += path.stat().st_size
        packages[pkg] = dict(bytes=size, version=dist.version)
    names = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        address = line.split(maxsplit=5)
        if len(address) != 6 or "site-packages/" not in address[5]:
            continue
        path = Path(address[5])
        if path.is_file():
            names.add(path)
    mapped = {
        str(p).split("site-packages/")[-1]: p.stat().st_size for p in sorted(names)
    }
    assets = {
        str(p.relative_to(ROOT))
        for p in MODEL.iterdir()
        if p.name
        in ("fit.json", "encoder.safetensors", "gallery.npz", "dictionary.json.gz")
    }
    files = {
        f: dict(bytes=(ROOT / f).stat().st_size, sha256=file_sha(ROOT / f))
        for f in sorted(code | assets)
    }
    return dict(
        project_files=files,
        project_bytes=sum(v["bytes"] for v in files.values()),
        asset_bytes=sum(files[f]["bytes"] for f in assets),
        imported_roots=sorted(roots),
        distributions=packages,
        torch_loaded="torch" in imported,
        mapped_site_files=mapped,
        mapped_site_file_bytes=sum(mapped.values()),
    )


def fit_vectors(numpy_reader, torch_reader):
    import numpy as np
    from ilm.seal_gloss import canonical
    from scripts.etym import shuowen_codh_source as crops

    roster = EVID / "shuowen_seal_gloss_data/fit.jsonl.gz"
    fit = authenticate(MODEL / "fit.json", FIT)
    check(
        file_sha(roster) == fit["bindings"][str(roster.relative_to(ROOT))],
        "Unknown FIT input order",
    )
    result = []
    with gzip.open(roster) as f, crops.crop_archive() as load:
        for line in islice(f, 32):
            row = json.loads(line)
            raw = load(row["id"])
            mask = canonical(raw)
            check(
                digest(raw) == row["source"]
                and digest(mask.tobytes()) == row["canonical_sha256"],
                "FIT bytes",
            )
            fixed, new = numpy_reader.query_vectors(mask)
            old_fixed, old = torch_reader.query_vectors(mask)
            same = np.array_equal(fixed, old_fixed)
            a, b = new.astype(np.float64), old.astype(np.float64)
            check(
                a.shape == b.shape == (96,)
                and np.isfinite(a).all()
                and np.isfinite(b).all(),
                "Bad vector",
            )
            result.append(
                dict(
                    id=row["id"],
                    source=row["source"],
                    optical_equal=same,
                    coordinate_max=float(np.abs(a - b).max()),
                    l2=float(np.linalg.norm(a - b)),
                    cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                )
            )
    check(
        len(result) == 32 and all(r["optical_equal"] for r in result),
        "Changed fixed optical descriptor",
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=EVID / "seal_numpy_serving")
    a = ap.parse_args()
    if a.output.exists():
        ap.error("Choose a new output directory")
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    check(
        len(affinity) == 1
        and int((cg / "memory.max").read_text()) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "Unexpected resource limits",
    )
    start = perf_counter()
    authenticate(MODEL / "fit.json", FIT)
    stored, panel = sources()
    with TemporaryDirectory(dir=ROOT / "artifacts") as temp:
        tmp = Path(temp)
        paths = []
        for i, (raw, _, _) in enumerate(panel):
            path = tmp / f"{i}.jpg"
            path.write_bytes(raw)
            paths.append(str(path))
        cold = {m: {} for m in BACKENDS}
        for n in (1, 48):
            for m in BACKENDS if n == 1 else reversed(BACKENDS):
                cold[m][n] = cold_cli(m, paths[:n], panel[:n], tmp)
        footprints = {}
        probe = (
            "import json,sys; from scripts.verify_seal_numpy_serving import footprint; "
            "print(json.dumps(footprint(*sys.argv[1:])))"
        )
        for m in BACKENDS:
            proc = subprocess.run(
                [sys.executable, "-c", probe, m, paths[0]],
                cwd=ROOT,
                capture_output=True,
                check=True,
                timeout=65,
            )
            footprints[m] = json.loads(proc.stdout)

    from scripts.read_seal_batch import load_reader

    readers = {m: load_reader(m, MODEL) for m in BACKENDS}
    vectors = fit_vectors(readers["numpy"], readers["torch"].reader)
    warm = []
    for iteration in range(7):
        for m in BACKENDS if iteration % 2 == 0 else reversed(BACKENDS):
            timings = []
            matches = 0
            for raw, expected, _ in panel:
                before = perf_counter()
                value = readers[m].read(raw)
                timings.append(perf_counter() - before)
                matches += value == expected
            if iteration:
                warm.append(
                    dict(
                        backend=m,
                        iteration=iteration,
                        equal=matches,
                        seconds=timings,
                        total=sum(timings),
                    )
                )
    comparisons = []
    for raw, expected, meta in stored.values():
        value = readers["numpy"].read(raw)
        record = dict(
            **meta,
            equal=(expected == value),
            expected_sha256=digest(encoded(expected)),
            returned_sha256=digest(encoded(value)),
        )
        if expected != value:
            record.update(expected=expected, returned=value)
        comparisons.append(record)
    counts = {
        s: dict(
            Counter(
                "matched" if r["equal"] else "different"
                for r in comparisons
                if r["split"] == s
            )
        )
        for s in ("dev", "test")
    }
    with TemporaryDirectory(dir=a.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        evidence = {
            "comparison.jsonl.gz": gzip.compress(
                b"".join(map(encoded, comparisons)), mtime=0
            ),
            "fit_vectors.json": encoded(vectors),
            "warm.json": encoded(warm),
            "deployment.json": encoded(footprints),
        }
        for name, data in evidence.items():
            (stage / name).write_bytes(data)
        pins = {
            str(p.relative_to(ROOT)): file_sha(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "references/seal_numpy_serving_protocol.md",
                MODEL / "fit.json",
                NATIVE / "freeze.json",
                RESERVATION,
                ROOT / "ilm/seal_gloss_numpy.py",
                ROOT / "ilm/seal_gloss.py",
                ROOT / "ilm/seal_gloss_reader.py",
                ROOT / "ilm/seal_lexical_lookup.py",
                ROOT / "scripts/read_seal_batch.py",
                ROOT / "tests/test_seal_gloss_numpy.py",
            ]
        }
        receipt = dict(
            bindings=pins,
            files={k: digest(v) for k, v in evidence.items()},
            cases=counts,
            fits=len(vectors),
            optical_equal=sum(r["optical_equal"] for r in vectors),
            maximum_coordinate_drift=max(r["coordinate_max"] for r in vectors),
            maximum_l2_drift=max(r["l2"] for r in vectors),
            minimum_cosine=min(r["cosine"] for r in vectors),
            panel=[m["id"] for _, _, m in panel],
            cold=cold,
            warm={
                m: median(r["total"] for r in warm if r["backend"] == m)
                for m in BACKENDS
            },
            affinity=affinity,
            memory_max=int((cg / "memory.max").read_text()),
            swap_max=0,
            elapsed_seconds=perf_counter() - start,
        )
        (stage / "result.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
        )
        stage.rename(a.output)
    print(file_sha(a.output / "result.json"))


if __name__ == "__main__":
    main()
