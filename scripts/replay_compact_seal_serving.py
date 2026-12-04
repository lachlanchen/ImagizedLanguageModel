"""Check saved answers and measure the three normal seal-reader serving paths."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

from scripts.etym import shuowen_codh_source as codh
from scripts.replay_seal_radical_cli import digest

ROOT = Path.cwd()
DATA = Path("references/evidence/shuowen_seal_gloss_data")
ORIGINAL = DATA.with_name("seal_radical_reading")
OUT = DATA.with_name("seal_radical_serving_replay")
PANEL = DATA.with_name("seal_radical_assessment") / "reservation.json"
NATIVE_PIN = "f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c"
PANEL_PIN = "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98"
METHODS = ("compact", "exhaustive", "original")
SPLITS = ("dev", "test")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path.read_bytes() == content, "Existing evidence differs: " + str(path))
    else:
        with path.open("xb") as f:
            f.write(content)


def inputs(args):
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    check(
        len(os.sched_getaffinity(0)) == 1
        and (cg / "memory.swap.max").read_text().strip() == "0"
        and int((cg / "memory.max").read_text()) <= 2 * 1024**3,
        "Wrong CPU or cgroup limits",
    )
    index = args.index_receipt
    check(digest(index) == args.index_sha, "Index does not match external fit pin")
    index_record = json.loads(index.read_bytes())
    check(
        digest(index.parent / "routes.json.gz") == index_record["routes_sha256"],
        "Changed compiled routes",
    )
    check(
        digest(Path("ilm/compact_seal_writer.py")) == args.runtime_sha,
        "Changed compact runtime",
    )
    check(
        digest(ORIGINAL / "freeze.json") == NATIVE_PIN and digest(PANEL) == PANEL_PIN,
        "Original release/panel differs",
    )
    for path in (index, ORIGINAL / "freeze.json"):
        receipt = json.loads(path.read_bytes())
        for base, label in ((path.parent, "files"), (ROOT, "bindings")):
            for name, pin in receipt.get(label, {}).items():
                check(digest(base / name) == pin, "Broken binding: " + name)
    return json.loads((ORIGINAL / "freeze.json").read_bytes())["radicals"]


def corpus(radicals, selected=None):
    rows = []
    with codh.crop_archive() as jpeg:
        for split, n in zip(SPLITS, (679, 707), strict=True):
            with ZipFile(ORIGINAL / (split + ".pixels.zip")) as archive, gzip.open(
                ORIGINAL / (split + ".emissions.jsonl.gz")
            ) as native, gzip.open(DATA / (split + ".sources.jsonl.gz")) as src:
                count = 0
                for source, record in zip(
                    map(json.loads, src), map(json.loads, native), strict=True
                ):
                    count += 1
                    check(
                        all(
                            source[k] == record[k]
                            for k in ("id", "group", "split", "source")
                        ),
                        "Source address differs",
                    )
                    if selected is not None and record["id"] not in selected:
                        continue
                    raw = jpeg(record["id"])
                    check(
                        raw == archive.read(record["source"] + ".jpg")
                        and sha256(raw).hexdigest() == record["source"],
                        "JPEG mismatch",
                    )
                    arm = record["arms"]["radical"]
                    top = sorted(
                        zip(radicals, record["q"], strict=True),
                        key=lambda x: (-x[1], x[0]),
                    )[:5]
                    expected = dict(
                        source=record["source"],
                        arm="radical",
                        radical_top1=record["radical_top1"],
                        radical_top5=[list(x) for x in top],
                        **arm,
                    )
                    png = archive.read(arm["png"] + ".png") if arm["png"] else None
                    check(
                        png is None or sha256(png).hexdigest() == arm["png"],
                        "Invalid original answer",
                    )
                    rows.append((split, record["id"], raw, expected, png))
                check(count == n, "Incomplete signed cohort")
    return rows


def normalized(record):
    return dict(record, radical_top5=[list(x) for x in record["radical_top5"]])


def parity(args, radicals):
    from ilm.compact_seal_writer import OpeningReader

    rows = corpus(radicals)
    reader = OpeningReader.load(backend=args.backend)
    cases = []
    counts = Counter()
    drift = Counter()
    for split, rid, source, expected, pixels in rows:
        record, png = reader.read(source)
        record = normalized(record)
        keys = set(record) | set(expected)
        changed = [
            k
            for k in sorted(keys)
            if k not in record
            or k not in expected
            or encode(record[k]) != encode(expected[k])
        ]
        for k in ("probability", "route_mass"):
            if k in record and k in expected:
                drift[k] = max(drift[k], abs(record[k] - expected[k]))
        if "radical_top5" in record and [s[0] for s in record["radical_top5"]] == [
            s[0] for s in expected["radical_top5"]
        ]:
            drift["top5_probability"] = max(
                drift["top5_probability"],
                max(
                    abs(v[1] - w[1])
                    for v, w in zip(
                        record["radical_top5"], expected["radical_top5"], strict=True
                    )
                ),
            )
        equal_png = png == pixels
        counts.update(changed)
        counts["different_record"] += bool(changed)
        counts["different_pixels"] += not equal_png
        out = dict(
            split=split,
            id=rid,
            source=expected["source"],
            expected=sha256(encode(expected)).hexdigest(),
            actual=sha256(encode(record)).hexdigest(),
            png=sha256(png).hexdigest() if png is not None else None,
            pixels_equal=equal_png,
        )
        if changed:
            out["discrepancies"] = {
                k: dict(original=expected.get(k), restored=record.get(k))
                for k in changed
            }
        cases.append(out)
    dest = OUT / (args.backend + ".jsonl.gz")
    save(dest, gzip.compress(b"".join(map(encode, cases)), mtime=0))
    summary = dict(
        backend=args.backend,
        cases=len(cases),
        by_split=Counter(v["split"] for v in cases),
        differences=counts,
        max_abs=drift,
        original=NATIVE_PIN,
        index=args.index_sha,
        runtime=args.runtime_sha,
        ledger=digest(dest),
    )
    save(OUT / (args.backend + ".parity.json"), encode(summary))
    print(summary)


def package_probe():
    """Standalone worker. Start observing before importing the reader or any project model."""
    import json
    import os
    from pathlib import Path
    import resource
    import sys
    from time import perf_counter_ns

    root = Path.cwd()
    reads = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(root / "models"):
                reads.add(str(p.relative_to(root)))

    sys.addaudithook(audit)
    from ilm.compact_seal_writer import OpeningReader

    start = perf_counter_ns()
    reader = OpeningReader.load(backend=sys.argv[1])
    restore = perf_counter_ns() - start
    raw = Path(sys.argv[2]).read_bytes()
    answer, _ = reader.read(raw)
    modules = {
        str(Path(m.__file__).resolve().relative_to(root))
        for k, m in sys.modules.items()
        if (k == "ilm" or k.startswith("ilm.")) and getattr(m, "__file__", None)
    }
    print(
        json.dumps(
            dict(
                files=sorted(reads | modules),
                model_files=sorted(reads),
                restore_ns=restore,
                gloss=answer["gloss"],
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch_loaded="torch" in sys.modules,
            )
        )
    )


def cold(args, radicals):
    env = os.environ.copy()
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        first_ids = []
        for s in SPLITS:
            with gzip.open(DATA / (s + ".sources.jsonl.gz")) as f:
                first_ids.append(json.loads(next(f))["id"])
        cases = corpus(radicals, set(first_ids))
        result = {}
        bundle = {}
        probe = inspect.getsource(package_probe) + "\npackage_probe()"
        for split, rid, jpeg, expected, png in cases:
            result[split] = {}
            source = tmp / (split + ".jpg")
            source.write_bytes(jpeg)
            for backend in METHODS:
                target = tmp / (backend + "-" + split)
                rss = tmp / "rss"
                cmd = [
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    str(rss),
                    sys.executable,
                    "-m",
                    "scripts.read_seal_opening",
                    str(source),
                    "--backend",
                    backend,
                    "--out-dir",
                    str(target),
                ]
                start = perf_counter_ns()
                run = subprocess.run(cmd, capture_output=True, env=env, timeout=60)
                end = perf_counter_ns()
                check(run.returncode == 0, "CLI failed: " + run.stderr.decode())
                actual = json.loads((target / "answer.json").read_bytes())
                check(
                    encode(actual) == encode(expected)
                    and (target / "answer.png").read_bytes() == png,
                    "Cold output or PNG differs",
                )
                result[split][backend] = dict(
                    id=rid,
                    source=expected["source"],
                    png=expected["png"],
                    json_digest=digest(target / "answer.json"),
                    wall_ns=end - start,
                    peak_rss_kib=int(rss.read_text().strip()),
                )
                audit = subprocess.run(
                    [sys.executable, "-c", probe, backend, str(source)],
                    capture_output=True,
                    check=True,
                    env=env,
                    timeout=60,
                )
                info = json.loads(audit.stdout)
                check(
                    info["gloss"] == expected["gloss"],
                    "Warm API produced different opening",
                )
                result[split][backend]["restore_ns"] = info["restore_ns"]
                code_and_assets = set(info["files"]) | {"scripts/read_seal_opening.py"}
                # Include the existing notices required when the optical palette is redistributed.
                code_and_assets.update(
                    str(p) for p in Path("models/seal_gloss_ink").glob("*.LICENSE.txt")
                )
                inventory = {
                    p: dict(bytes=Path(p).stat().st_size, sha256=digest(Path(p)))
                    for p in sorted(code_and_assets)
                }
                if backend in bundle:
                    check(
                        inventory == bundle[backend]["files"],
                        "Readers accessed different assets by crop",
                    )
                bundle[backend] = dict(
                    files=inventory,
                    bytes=sum(f["bytes"] for f in inventory.values()),
                    model_files=info["model_files"],
                    torch_loaded=info["torch_loaded"],
                )
        save(
            OUT / "cold.json",
            encode(
                dict(
                    cases=result,
                    packages=bundle,
                    index=args.index_sha,
                    runtime=args.runtime_sha,
                )
            ),
        )
    print("Cold cases and package inventories verified")


def warm(args, radicals):
    from ilm.compact_seal_writer import OpeningReader

    panel = json.loads(PANEL.read_bytes())["cases"]
    lookup = {v[1]: v for v in corpus(radicals, {r["id"] for r in panel})}
    cases = [lookup[p["id"]] for p in panel]
    check(len(cases) == 48, "Incomplete warm panel")
    readers = {a: OpeningReader.load(backend=a) for a in METHODS}
    for reader in readers.values():
        record, png = reader.read(cases[0][2])
        check(
            normalized(record) == cases[0][3] and png == cases[0][4],
            "Warm-up parity failed",
        )
    passes = []
    for i in range(5):
        order = METHODS if i % 2 == 0 else METHODS[::-1]
        obs = {}
        for a in order:
            runs = []
            for split, rid, source, expected, expected_png in cases:
                start = perf_counter_ns()
                record, png = readers[a].read(source)
                elapsed = perf_counter_ns() - start
                check(
                    encode(normalized(record)) == encode(expected)
                    and png == expected_png,
                    "Timed output differs",
                )
                runs.append(dict(id=rid, split=split, ns=elapsed))
            obs[a] = dict(cases=runs, total_ns=sum(r["ns"] for r in runs))
        passes.append(dict(ordinal=i, order=order, methods=obs))
    stats = {}
    for a in METHODS:
        sums = [p["methods"][a]["total_ns"] for p in passes]
        ns = [v["ns"] for p in passes for v in p["methods"][a]["cases"]]
        stats[a] = dict(
            pass_sums_ns=sums,
            median_pass_ns=statistics.median(sums),
            call_median_ns=statistics.median(ns),
            calls=len(ns),
        )
    save(
        OUT / "warm.json",
        encode(
            dict(
                panel=PANEL_PIN,
                index=args.index_sha,
                runtime=args.runtime_sha,
                passes=passes,
                summary=stats,
            )
        ),
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("parity", "cold", "warm"))
    p.add_argument("--backend", choices=METHODS)
    p.add_argument("--index-receipt", type=Path, required=True)
    p.add_argument("--index-sha", required=True)
    p.add_argument("--runtime-sha", required=True)
    args = p.parse_args()
    labels = inputs(args)
    if args.phase == "parity":
        check(args.backend is not None, "Specify one backend for parity")
        parity(args, labels)
    elif args.phase == "cold":
        cold(args, labels)
    else:
        warm(args, labels)
