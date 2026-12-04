"""Replay the first full line with an unseen spelling in each sealed split, on one CPU."""

from hashlib import sha256
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from ilm.tla_contextual_reader import encoded, file_sha
from scripts.etym import tla_open_form_data as data
from scripts.replay_tla_phrase_cli import isolated, verify

ROOT = data.ROOT
FREEZE = "fc389dc2794ae7b5c43eab3d8b4748dfc2c0e6e3ffe05d2f87ee96cbd4e9cab6"
RELEASE = ROOT / "references/evidence/tla_open_form_reading"
OUTPUT = ROOT / "references/evidence/tla_open_spelling_cli"
MODEL = Path("models/tla_open_spelling_reader")
ORIGINAL = Path("models/tla_contextual_reader")
MODES = dict(
    ordered="backoff",
    nearest="nearest",
    bag="bag",
    context_only="context_only",
    frequency="frequency",
    abstain="original",
)
FILES = [
    MODEL / "fit.json",
    MODEL / "counts.json.gz",
    ORIGINAL / "fit.json",
    ORIGINAL / "reader.json.gz",
    Path("ilm/__init__.py"),
    Path("ilm/tla_contextual_reader.py"),
    Path("ilm/tla_open_spelling.py"),
    Path("scripts/read_tla_open_spelling.py"),
]

WARM = """
import hashlib,json,sys
from time import perf_counter
from ilm.tla_contextual_reader import encoded
from ilm.tla_open_spelling import OpenReader
start=perf_counter()
model=OpenReader.load(sys.argv[1])
loaded=perf_counter()-start
reports={}
for split in ('dev','test'):
    raw=Path(split+'.png').read_bytes()
    stats={}
    for mode in sys.argv[2:]:
        model.predict(raw,mode)
        times=[]
        for _ in range(5):
            start=perf_counter()
            result=model.predict(raw,mode)
            times.append(perf_counter()-start)
        stats[mode]={'times':times,'sha256':hashlib.sha256(encoded(result)).hexdigest()}
    reports[split]=stats
assert 'torch' not in sys.modules and 'scipy' not in sys.modules
assert Path(sys.modules['ilm.tla_open_spelling'].__file__).resolve().is_relative_to(Path.cwd())
print(json.dumps({'load_seconds':loaded,'splits':reports}))
"""


def package_sizes():
    result = {}
    for name in ("numpy", "Pillow", "rapidfuzz"):
        dist = distribution(name)
        files = {dist.locate_file(p).resolve() for p in dist.files or []}
        result[name] = dict(
            version=dist.version,
            installed_files_bytes=sum(p.stat().st_size for p in files if p.is_file()),
        )
    return result


def pick(split, archive):
    source = next(s for s in data.inputs(split) if any(w.oov for w in s.words))
    first = next(
        r
        for r in data.native.records(RELEASE / (split + ".emissions.jsonl.gz"))
        if any(w["oov"] for w in r["words"])
    )
    if (first["id"], first["component"], first["source"]) != (
        source.id,
        source.component,
        source.png_sha256,
    ):
        raise ValueError("Original source-only selection disagrees")
    if archive.read(first["source"] + ".png") != source.png:
        raise ValueError("Line image differs")
    for word, record in zip(source.words, first["words"], strict=True):
        if (
            (
                word.word,
                word.start,
                word.end,
                word.form_sha256,
                word.id,
                word.position,
                word.oov,
            )
            != tuple(
                record[k]
                for k in (
                    "word",
                    "start",
                    "end",
                    "form_sha256",
                    "id",
                    "position",
                    "oov",
                )
            )
            or archive.read(record["focal_png"] + ".png") != word.png
            or data.native.read(word.png) != (word.keys,)
        ):
            raise ValueError("Focal image, status or source offsets differ")
    return source, first


def run(scratch):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Use one pinned CPU")
    verify(RELEASE / "freeze.json", FREEZE)
    freeze = json.loads((RELEASE / "freeze.json").read_bytes())
    for root, pins in ((ROOT, freeze["bindings"]), (RELEASE, freeze["files"])):
        for k, h in pins.items():
            verify(root / k, h)
    bundle = scratch / "bundle"
    sizes = {}
    for path in FILES:
        to = bundle / path
        to.parent.mkdir(parents=True, exist_ok=True)
        os.link(ROOT / path, to)
        sizes[str(path)] = dict(bytes=to.stat().st_size, sha256=file_sha(to))
    # In this installation Pillow and RapidFuzz live in the user site.
    # Expose only the actual three distributions and their adjacent libraries.
    env_dirs = []
    for package in ("numpy", "Pillow", "rapidfuzz"):
        dist = distribution(package)
        for name in sorted({p.parts[0] for p in dist.files or []}):
            if name not in {"numpy", "PIL", "rapidfuzz"} and not name.endswith(
                (".libs", ".dist-info")
            ):
                continue
            target = dist.locate_file(name)
            if target.is_dir():
                (bundle / name).symlink_to(target.resolve(), target_is_directory=True)
                env_dirs.append(name)
    versions = json.loads(
        isolated(
            bundle,
            "import json,numpy,PIL,rapidfuzz; print(json.dumps([numpy.__version__,PIL.__version__,rapidfuzz.__version__]))",
        )
    )
    if versions != [distribution(k).version for k in ("numpy", "Pillow", "rapidfuzz")]:
        raise ValueError("Isolated package versions differ")
    result = dict(
        package_directories=env_dirs,
        freeze_sha256=FREEZE,
        bindings=len(freeze["bindings"]),
        archives=freeze["files"],
        script_sha256=file_sha(Path(__file__)),
        project_files=sizes,
        project_bytes=sum(s["bytes"] for s in sizes.values()),
        packages=package_sizes(),
        python=sys.version,
        affinity=sorted(os.sched_getaffinity(0)),
        splits={},
    )
    cases = {}
    with ZipFile(RELEASE / "pixels.zip") as archive:
        for split in ("dev", "test"):
            source, case = pick(split, archive)
            cases[split] = case
            (bundle / (split + ".png")).write_bytes(source.png)
    warm = json.loads(isolated(bundle, WARM, MODEL, *MODES))
    result["fresh_restore_seconds"] = warm["load_seconds"]
    for split, case in cases.items():
        oov = [w for w in case["words"] if w["oov"]]
        info = dict(
            id=case["id"],
            component=case["component"],
            source=case["source"],
            first_oov_id=oov[0]["id"],
            focal_png=oov[0]["focal_png"],
            known=len(case["words"]) - len(oov),
            oov=len(oov),
            modes={},
        )
        for mode, arm in MODES.items():
            start = monotonic()
            isolated(
                bundle,
                "import runpy; runpy.run_module('scripts.read_tla_open_spelling',run_name='__main__'); assert 'torch' not in sys.modules",
                "--source",
                split + ".png",
                "--model",
                MODEL,
                "--mode",
                mode,
                "--output",
                "answer.json",
            )
            elapsed = monotonic() - start
            path = bundle / "answer.json"
            actual = json.loads(path.read_bytes())
            expected = dict(
                mode=mode,
                source_sha256=case["source"],
                words=[w["arms"][arm] for w in case["words"]],
            )
            k = warm["splits"][split][mode]
            if actual != expected or sha256(encoded(actual)).hexdigest() != k["sha256"]:
                raise ValueError("CLI or warm call differs: " + split + "/" + mode)
            for word, prediction in zip(case["words"], actual["words"], strict=True):
                if not word["oov"] and prediction != word["arms"]["original"]:
                    raise ValueError("Known record changed")
                if word["oov"] and (
                    (arm == "original") != (prediction["status"] == "unknown_form")
                    or arm != "original"
                    and prediction["candidate_count"] != 12896
                ):
                    raise ValueError("Incorrect open-spelling coverage")
            info["modes"][mode] = dict(
                cli_wall_seconds=elapsed,
                cli_bytes_sha256=file_sha(path),
                warm_seconds=k["times"],
                record_sha256=k["sha256"],
            )
        result["splits"][split] = info
    return result


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with TemporaryDirectory(dir=ROOT / "artifacts", prefix="tla-open-cli-") as tmp:
        result = run(Path(tmp))
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        stage = Path(tmp) / "replay"
        stage.mkdir()
        (stage / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(OUTPUT)
    print(file_sha(OUTPUT / "replay.json"))
