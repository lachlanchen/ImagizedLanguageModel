"""Restore the two public dictionary CLIs from explicit offline project files."""

from importlib.metadata import distribution
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ilm.tla_contextual_reader import encoded, file_sha
from scripts.replay_tla_open_spelling import FILES, package_sizes
from scripts.replay_tla_phrase_cli import isolated
from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
MODEL = Path("models/tla_dictionary_reader")
ADDITIONS = [
    MODEL / "fit.json",
    MODEL / "dictionary.json.gz",
    MODEL / "tiles.bin.gz",
    Path("ilm/tla_dictionary_reader.py"),
    Path("scripts/read_tla_dictionary.py"),
]
INDEXED = [
    Path("ilm/tla_indexed_dictionary_reader.py"),
    Path("ilm/tla_dictionary_lookup.py"),
    Path("scripts/read_indexed_tla_dictionary.py"),
]


def verify():
    needed = (
        [p for p in FILES if p.name != "read_tla_open_spelling.py"]
        + ADDITIONS
        + INDEXED
    )
    files = {
        str(p): dict(bytes=(ROOT / p).stat().st_size, sha256=file_sha(ROOT / p))
        for p in needed
    }
    cases = {}
    assessment = ROOT / "references/evidence/tla_dictionary_reading_assessment"
    if (
        file_sha(assessment / "result.json")
        != "def975b4c5315bd004ff4d0828e5c4bba36b1143c3be907cd79aee2975f059b1"
    ):
        raise ValueError("Changed joined assessment")
    info = json.loads((assessment / "result.json").read_bytes())
    if file_sha(assessment / "specimens.zip") != info["files"]["specimens.zip"]:
        raise ValueError("Changed original specimens")
    with TemporaryDirectory(dir=ROOT / "artifacts") as tmp, ZipFile(
        assessment / "specimens.zip"
    ) as z:
        bundle = Path(tmp)
        for p in needed:
            dest = bundle / p
            dest.parent.mkdir(exist_ok=True, parents=True)
            os.link(ROOT / p, dest)
        for pkg in ("numpy", "Pillow", "rapidfuzz"):
            dist = distribution(pkg)
            for name in sorted({p.parts[0] for p in dist.files or []}):
                loc = Path(dist.locate_file(name))
                if name.startswith((".", "/")) or not loc.is_dir():
                    continue
                (bundle / name).symlink_to(loc.resolve(), target_is_directory=True)
        code = 'import runpy; runpy.run_module(sys.argv.pop(1),run_name="__main__")'
        for split, role in (("test", "gain"), ("dev", "loss")):
            prefix = f"{split}/first_{role}/"
            sample = json.loads(z.read(prefix + "case.json"))
            (bundle / "source.png").write_bytes(z.read(prefix + "source.png"))
            checks = {}
            for variant, mod in (
                ("dense", "scripts.read_tla_dictionary"),
                ("indexed", "scripts.read_indexed_tla_dictionary"),
            ):
                isolated(
                    bundle,
                    code,
                    mod,
                    "--source",
                    "source.png",
                    "--output",
                    "answer.json",
                    "--html",
                    "answer.html",
                )
                result = json.loads((bundle / "answer.json").read_bytes())
                word = result["words"][sample["position"]]
                if (
                    word["full"] != sample["full"]
                    or word["dictionary_entries"][0] != sample["witness_entries"]
                ):
                    raise ValueError("Unreproduced source or entry")
                if (bundle / "answer.html").read_bytes() != (
                    ROOT / MODEL / "examples" / f"{split}_{role}.html"
                ).read_bytes():
                    raise ValueError("Interlinear page differs")
                checks[variant] = {
                    "json_sha256": file_sha(bundle / "answer.json"),
                    "html_sha256": file_sha(bundle / "answer.html"),
                }
            if checks["dense"] != checks["indexed"]:
                raise ValueError("CLI evidence differs")
            cases[sample["id"]] = checks
    receipt = dict(
        project_files=files,
        dense_bytes=sum(files[str(p)]["bytes"] for p in needed if p not in INDEXED),
        indexed_bytes=sum(f["bytes"] for f in files.values()),
        python_packages=package_sizes(),
        cases=cases,
    )
    out = ROOT / MODEL / "deployment.json"
    raw = encoded(receipt) + b"\n"
    if out.exists() and out.read_bytes() != raw:
        raise ValueError("Existing deployment changed")
    out.write_bytes(raw)
    return receipt


if __name__ == "__main__":
    r = verify()
    print(r["dense_bytes"], r["indexed_bytes"], list(r["cases"]))
