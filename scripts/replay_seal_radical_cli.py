"""Replay both first original seal crops through four public CLI choices on one CPU."""

import argparse
import gzip
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "references/evidence"
RELEASE = EVID / "seal_radical_reading"
PIN = "f112242cd93ca622669e0827ac53f446d1eb0d4784cc883467350a01840c494c"
ARMS = ("radical", "direct", "nearest", "prior")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        out = sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            out.update(chunk)
    return out.hexdigest()


def process(args, directory, env):
    start = perf_counter()
    call = subprocess.run(
        args, cwd=directory, env=env, capture_output=True, check=True, timeout=70
    )
    return call.stdout, perf_counter() - start


def warm_worker():
    from hashlib import sha256
    import json
    import os
    from pathlib import Path
    import resource
    import sys
    from time import perf_counter

    root = Path.cwd()
    reads = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(root / "models"):
                reads.add(str(p.relative_to(root)))

    sys.addaudithook(audit)
    from scripts.write_seal_radical import Reader

    start = perf_counter()
    reader = Reader.load()
    restore = perf_counter() - start
    timings = {}
    for tag, filename in zip(("dev", "test"), sys.argv[1:], strict=True):
        source = Path(filename).read_bytes()
        times = []
        for i in range(6):
            start = perf_counter()
            record, pixels = reader.read(source)
            elapsed = perf_counter() - start
            output = dict(
                record=record,
                pixels={k: sha256(raw).hexdigest() for k, raw in pixels.items()},
            )
            if i:
                assert output == first
                times.append(elapsed)
            else:
                first = output
        timings[tag] = dict(times=times, **first)
    code = []
    for name, module in tuple(sys.modules.items()):
        if name == "ilm" or name.startswith(("ilm.", "scripts.")):
            file = getattr(module, "__file__", None)
            if file:
                code.append(str(Path(file).resolve().relative_to(root)))
    print(
        json.dumps(
            dict(
                cases=timings,
                restore=restore,
                reads=sorted(reads),
                code=sorted(code),
                torch_loaded="torch" in sys.modules,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EVID / "seal_radical_cli")
    args = parser.parse_args()
    out = args.output.resolve()
    check(not out.exists(), "Choose a new output directory")
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    check(
        len(affinity) == 1
        and int((cg / "memory.max").read_text()) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "Expected one core, 2 GiB or less, no swap",
    )
    start = perf_counter()
    check(digest(RELEASE / "freeze.json") == PIN, "Unknown release")
    seal = json.loads((RELEASE / "freeze.json").read_bytes())
    for base, group in [(RELEASE, "files"), (ROOT, "bindings")]:
        for name, pin in seal[group].items():
            check(digest(base / name) == pin, name)
    paths = {"ilm/__init__.py", "scripts/write_seal_radical.py"} | {
        name for name in seal["bindings"] if name.startswith(("models/", "ilm/"))
    }
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    env.pop("PYTHONPATH", None)
    # The earlier fit pins the original publisher ZIP. Only two named JPEGs
    # are extracted and they stay in a temporary, private directory.
    from scripts.etym.shuowen_codh_source import ARCHIVE

    original_pin = json.loads((ROOT / "models/seal_radical_eye/fit.json").read_bytes())[
        "source_zip_sha256"
    ]
    check(digest(ARCHIVE) == original_pin, "Different publisher bytes")
    cases = {}
    archived = {}
    with TemporaryDirectory(dir=ROOT / "artifacts") as work, TemporaryDirectory(
        dir=out.parent
    ) as public:
        tmp = Path(work)
        bundle = tmp / "deployment"
        staged = Path(public) / "results"
        staged.mkdir()
        for name in paths:
            dst = bundle / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / name, dst)
        with ZipFile(ARCHIVE) as original:
            for tag in ("dev", "test"):
                source_file = (
                    EVID / "shuowen_seal_gloss_data" / (tag + ".sources.jsonl.gz")
                )
                prep = json.loads(
                    (source_file.parent / "preparation.json").read_bytes()
                )
                check(
                    digest(source_file) == prep["files"][source_file.name],
                    "Changed source roster",
                )
                with gzip.open(source_file) as sources:
                    address = json.loads(next(sources))
                with gzip.open(RELEASE / (tag + ".emissions.jsonl.gz")) as f:
                    row = json.loads(next(f))
                check(
                    all(
                        row[k] == address[k] for k in ("id", "source", "split", "group")
                    ),
                    "Different first source",
                )
                top = sorted(
                    zip(seal["radicals"], row["q"], strict=True),
                    key=lambda pair: (-pair[1], pair[0]),
                )[:5]
                cases[tag] = dict(
                    id=row["id"], source=row["source"], group=row["group"], arms={}
                )
                source = tmp / (tag + ".jpg")
                with ZipFile(RELEASE / (tag + ".pixels.zip")) as pixels:
                    raw = original.read(address["member"])
                    check(
                        raw == pixels.read(row["source"] + ".jpg")
                        and sha256(raw).hexdigest() == row["source"],
                        "Different JPEG",
                    )
                    source.write_bytes(raw)
                    for arm in ARMS:
                        dest = staged / tag / arm
                        expected = dict(
                            source=row["source"],
                            arm=arm,
                            radical_top1=row["radical_top1"],
                            radical_top5=[list(x) for x in top],
                            **row["arms"][arm],
                        )
                        payload, seconds = process(
                            [
                                "/usr/bin/time",
                                "-f",
                                "%M",
                                "-o",
                                str(tmp / "rss"),
                                sys.executable,
                                "-m",
                                "scripts.write_seal_radical",
                                str(source),
                                "--arm",
                                arm,
                                "--out-dir",
                                str(dest),
                            ],
                            bundle,
                            env,
                        )
                        check(
                            (dest / "answer.json").read_bytes() == payload
                            and json.loads(payload) == expected,
                            "CLI fields differ",
                        )
                        key = expected["png"]
                        if key is None:
                            check(
                                not (dest / "answer.png").exists(),
                                "Unexpected optical output",
                            )
                        else:
                            blob = (dest / "answer.png").read_bytes()
                            check(
                                blob == pixels.read(key + ".png")
                                and sha256(blob).hexdigest() == key,
                                "CLI pixels differ",
                            )
                        cases[tag]["arms"][arm] = dict(
                            cold_s=seconds,
                            rss_kib=int((tmp / "rss").read_text()),
                            answer_json_sha256=sha256(payload).hexdigest(),
                            png=key,
                            stop=expected["stop"],
                            gloss=expected["gloss"],
                        )
                archived[tag] = {
                    k: row[k] for k in ("arms", "q", "neighbors", "radical_top1")
                }
        code = inspect.getsource(warm_worker) + "\nwarm_worker()"
        payload, _ = process(
            [sys.executable, "-c", code, str(tmp / "dev.jpg"), str(tmp / "test.jpg")],
            bundle,
            env,
        )
        warm = json.loads(payload)
        check(not warm["torch_loaded"], "Unexpected Torch dependency")
        for tag, data in warm.pop("cases").items():
            check(data["record"] == archived[tag], "Full warm record differs")
            keys = {r["png"] for r in archived[tag]["arms"].values() if r["png"]}
            check(
                data["pixels"] == {key: key for key in keys},
                "Full warm PNG mapping differs",
            )
            cases[tag]["warm_s"] = data["times"]
        actual = set(warm["reads"] + warm["code"])
        check(
            actual <= paths and all(p.endswith(".LICENSE.txt") for p in paths - actual),
            "Unexpected deployment files",
        )
        files = {
            p: dict(
                bytes=(bundle / p).stat().st_size,
                sha256=digest(bundle / p),
                accessed=p in actual,
            )
            for p in sorted(paths)
        }
        receipt = dict(
            freeze_sha256=PIN,
            archive_sha256=original_pin,
            bindings=len(seal["bindings"]),
            archives=len(seal["files"]),
            reproducer_sha256=digest(Path(__file__)),
            cases=cases,
            deployment=files,
            loaded_project_bytes=sum(
                f["bytes"] for f in files.values() if f["accessed"]
            ),
            distributable_project_bytes=sum(f["bytes"] for f in files.values()),
            warm=warm,
            seconds=perf_counter() - start,
            affinity=affinity,
            memory_max=int((cg / "memory.max").read_text()),
            swap_max=0,
        )
        (staged / "replay.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        staged.rename(out)
    print(digest(out / "replay.json"))


if __name__ == "__main__":
    main()
