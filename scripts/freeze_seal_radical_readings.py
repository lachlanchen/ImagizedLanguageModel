"""Freeze all four answers on both complete source rosters before assessment."""

from hashlib import sha256
from pathlib import Path
import gzip
import json
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

from ilm.seal_radical_reading import Reader
from scripts.etym import shuowen_seal_gloss_data as data
from scripts.fit_seal_radical_writer import DATA, RESERVATION, digest, encoded


OUT = Path("references/evidence/seal_radical_reading")
PINS = {
    "models/seal_radical_writer/fit.json": "af2b4d10d64bf4df46ff68de31f169893a96286cffcdb50f45c71af30592ed0b",
    "models/seal_gloss_ink/manifest.json": "dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae",
    "models/seal_radical_eye/fit.json": "6d037d778d930a43c09f139e6cb4532f5efbc29110ff869eae7ff365058ef699",
    str(RESERVATION): "a507f4883d0a7fd728a6bbdc372a5b91f05f34ea0e0868f587f57d2707cf7f98",
    str(DATA / "preparation.json"): "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5",
}


def write_split(root, reader, split, original):
    rows, times, members = [], [], set()
    with ZipFile(root / (split + ".pixels.zip"), "x") as archive:
        for source in data.inputs(split):
            jpeg = original(source["id"])
            if sha256(jpeg).hexdigest() != source["source"]:
                raise ValueError("Source bytes differ")
            start = perf_counter()
            record, pixels = reader.read(jpeg)
            times.append(perf_counter() - start)
            rows.append({k: source[k] for k in ("split", "id", "group", "source")} | record)
            files = {k + ".png": v for k, v in pixels.items()}
            files[source["source"] + ".jpg"] = jpeg
            for name, blob in files.items():
                if name not in members:
                    archive.writestr(name, blob)
                    members.add(name)
    expected = {"dev": 679, "test": 707}[split]
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError("Incomplete source roster")
    packed = b"".join(encoded(record) + b"\n" for record in rows)
    (root / (split + ".emissions.jsonl.gz")).write_bytes(gzip.compress(packed, compresslevel=4, mtime=0))
    return times


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start, cpu = perf_counter(), process_time()
    bindings = dict(PINS)
    for name in list(PINS)[:3]:
        asset = Path(name)
        info = json.loads(asset.read_bytes())
        bindings.update({str(asset.parent / k): v for k, v in info["files"].items()})
        for k, v in info.get("bindings", {}).items():
            if k in bindings and bindings[k] != v:
                raise ValueError(f"Inconsistent training dependency {k}")
            bindings[k] = v
    for name in ("references/seal_radical_assessment_protocol.md", "references/seal_radical_writer_protocol.md",
                 "ilm/seal_gloss_ink.py", "ilm/seal_radical_reading.py", "scripts/write_seal_radical.py",
                 "scripts/freeze_seal_radical_readings.py"):
        bindings.setdefault(name, digest(name))
    if any(digest(k) != v for k, v in bindings.items()):
        raise ValueError("Changed release dependency")
    clock = perf_counter()
    reader = Reader.load()
    restore = perf_counter() - clock
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp) / OUT.name
        root.mkdir()
        with data.crop_archive() as original:
            timings = {s: write_split(root, reader, s, original) for s in ("dev", "test")}
        cost = dict(restore_seconds=restore, cases_seconds=timings, cpu_seconds=process_time()-cpu,
                    wall_seconds=perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (root / "cost.json").write_bytes(encoded(cost) + b"\n")
        freeze = dict(bindings=bindings, files={f.name: digest(f) for f in root.iterdir()},
                      radicals=reader.writer.radicals, counts={s: len(t) for s,t in timings.items()})
        (root / "freeze.json").write_bytes(encoded(freeze) + b"\n")
        root.rename(OUT)
    print(digest(OUT / "freeze.json"))


if __name__ == "__main__":
    main()
