"""Emit source-only answers and archive the original optical witnesses."""
import argparse
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

import pyarrow.parquet as pq
import torch
from ilm.seal_gloss import atlas_image
from ilm.seal_gloss_reader import SealReader, digest
from scripts.etym import shuowen_codh_source as data
from scripts.train_seal_gloss import ATLAS, MODEL, ROOT, json_bytes, read_rows


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha", required=True)
    parser.add_argument("--preparation", required=True, type=Path)
    parser.add_argument("--prep-sha", required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"references/evidence/shuowen_seal_gloss")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    if digest(MODEL/"fit.json") != args.fit_sha or digest(args.preparation) != args.prep_sha:
        raise ValueError("Terminal fit or source preparation mismatch")
    fit = json.loads((MODEL/"fit.json").read_text())
    for name, expected in fit["bindings"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed fit binding {name}")
    preparation = json.loads(args.preparation.read_text())
    paths = {}
    for split in ("dev", "test"):
        path = args.preparation.parent / (split + ".sources.jsonl.gz")
        if digest(path) != preparation["files"][path.name]:
            raise ValueError(f"Changed {split} roster")
        paths[split] = path
    start = time.perf_counter()
    reader = SealReader.load(MODEL)
    load_seconds = time.perf_counter() - start
    images = {}
    for batch in pq.ParquetFile(ATLAS).iter_batches(columns=["glyph_id", "bits"]):
        for row in batch.to_pylist():
            images[row["glyph_id"]] = row["bits"]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    counts = {}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, data.crop_archive() as load:
        dest = Path(tmp)
        for split, path in paths.items():
            outputs, times = [], []
            members = set()
            with ZipFile(dest / f"{split}.pixels.zip", "w", ZIP_DEFLATED) as archive:
                def save(raw, ext):
                    key = sha(raw)
                    name = f"{key}.{ext}"
                    if name not in members:
                        archive.writestr(name, raw)
                        members.add(name)
                    return key
                for row in read_rows(path):
                    source = load(row["id"])
                    if save(source, "jpg") != row["source"]:
                        raise ValueError("Original source digest mismatch")
                    start = time.perf_counter()
                    result = reader.read(source)
                    seconds = time.perf_counter() - start
                    times.append(seconds)
                    for arm in result["arms"].values():
                        ref = arm["ref"]
                        if ref is None:
                            arm["ref_image"] = None
                        elif ref in images:
                            buf = BytesIO()
                            atlas_image(images[ref]).save(buf, format="PNG")
                            arm["ref_image"] = save(buf.getvalue(), "png")
                        else:
                            arm["ref_image"] = save(load(ref), "jpg")
                    outputs.append(dict(id=row["id"], source=row["source"], group=row["group"],
                                        seconds=seconds, **result))
            raw = b"".join(json_bytes(r) + b"\n" for r in outputs)
            (dest / f"{split}.emissions.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
            counts[split] = dict(cases=len(outputs), statuses=dict(Counter(r["status"] for r in outputs)),
                                 excluded_exact_candidates=sum(r["excluded"] for r in outputs),
                                 sources_with_exclusions=sum(r["excluded"] > 0 for r in outputs),
                                 seconds=sum(times), median_seconds=statistics.median(times))
        bindings = dict(fit["bindings"])
        for p in [MODEL/"fit.json", args.preparation, Path(__file__).resolve(),
                  *(MODEL / name for name in fit["files"])]:
            bindings[str(p.resolve().relative_to(ROOT))] = digest(p)
        release = dict(bindings=bindings, files={p.name:digest(p) for p in sorted(dest.iterdir())},
                       counts=counts, cpu_threads=1, reader_load_seconds=load_seconds)
        (dest/"freeze.json").write_text(json.dumps(release, indent=2) + "\n")
        os.rename(dest, args.output)
    print(json.dumps({"sha":digest(args.output/"freeze.json"),"counts":counts}))


if __name__ == "__main__":
    main()
