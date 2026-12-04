"""Write the registered free replies on the two source-only internal panels."""

import argparse
from collections import Counter
import gzip
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZIP_STORED

from ilm import definition_count as language
from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.train_definition_count import FIT, ASSESS, PROTOCOL, encode, source_image, bindings


def donor_for(rows, i):
    for j in range(1, len(rows)):
        row = rows[(i + j) % len(rows)]
        if row["group"] != rows[i]["group"]:
            return row
    raise ValueError("No different-family donor")


def freeze(fit_sha, reservation_sha):
    if data.NATIVE.exists():
        raise FileExistsError(data.NATIVE)
    fit = old.read(FIT / "fit.json", fit_sha)
    reserve = old.read(data.RESERVATION, reservation_sha)
    old.check(reserve["preparation_sha256"] == data.PREPARATION_SHA256, "Wrong enrollment")
    old.check(all(old.sha(old.ROOT / k) == v for k,v in fit["bindings"].items()), "Training binding changed")
    paths = [data.RECEIPT, data.RESERVATION, data.PUBLIC / "panel.json", Path(__file__).resolve(),
             old.ROOT / "scripts/train_definition_count.py", old.ROOT / "scripts/write_count_definition.py",
             Path(data.__file__), PROTOCOL, ASSESS, FIT / "fit.json"]
    paths.extend(FIT / name for name in fit["files"])
    paths.extend(data.PUBLIC / (s+".sources.jsonl.gz") for s in data.SPLITS)
    pins = fit["bindings"] | bindings(paths)
    start, cpu = perf_counter(), process_time()
    models = {mode: language.Model.load(FIT, mode) for mode in language.MODES}
    load_seconds = perf_counter() - start
    stats = {}
    with TemporaryDirectory(dir=data.NATIVE.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        for split in data.SPLITS:
            sources = list(data.sources(split))
            rows, pixels, stops = [], {}, Counter()
            for item in reserve["cases"][split]:
                i = item["ordinal"]
                row = sources[i]
                old.check(all(item[k] == row[k] for k in ("id","group","source")), "Wrong panel order")
                donor = donor_for(sources, i)
                raw = source_image(row)
                exchanged = source_image(row, donor["base_gloss"])
                exchange_sha = old.digest(exchanged)
                pixels[row["source"]] = raw
                pixels[exchange_sha] = exchanged
                arms = {}
                for mode in (*language.MODES, "exchanged", "base"):
                    before = perf_counter()
                    if mode == "base":
                        text = ink.read_source(raw)["base_gloss"]
                        answer = dict(text=text, stop="eos" if text else "empty", length=len(text.split()), png=ink.answer(text))
                    else:
                        swapped = mode == "exchanged"
                        model = models["ordered" if swapped else mode]
                        answer = model.predict(exchanged if swapped else raw)
                    elapsed = perf_counter() - before
                    png = answer.pop("png")
                    old.check(ink.read_answer(png) == answer["text"], "Output did not roundtrip")
                    key = old.digest(png)
                    pixels[key] = png
                    arms[mode] = dict(**answer, png=key, seconds=elapsed)
                    stops[(mode,answer["stop"])] += 1
                rows.append(dict(id=row["id"],group=row["group"],source=row["source"],ordinal=i,
                                 donor_id=donor["id"],exchanged_source=exchange_sha,arms=arms))
            (stage/(split+".emissions.jsonl.gz")).write_bytes(gzip.compress(b"".join(map(encode,rows)),mtime=0))
            with ZipFile(stage/(split+".pixels.zip"), "w", ZIP_STORED) as z:
                for key, png in pixels.items():
                    z.writestr(key+".png", png)
            stats[split] = {m:{s:stops[m,s] for s in ("eos","empty","cap")} for m in arms}
        files = {p.name:old.sha(p) for p in stage.iterdir()}
        old.check(all(old.sha(old.ROOT/k) == v for k,v in pins.items()), "Input changed during emission")
        seal = dict(files=files,bindings=pins,counts=stats,load_seconds=load_seconds,elapsed=perf_counter()-start,
                    cpu_seconds=process_time()-cpu,affinity=sorted(os.sched_getaffinity(0)),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage/"freeze.json").write_bytes(encode(seal))
        stage.rename(data.NATIVE)
    return old.sha(data.NATIVE/"freeze.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit-sha",required=True)
    p.add_argument("--reservation-sha",required=True)
    a = p.parse_args()
    print(freeze(a.fit_sha,a.reservation_sha),flush=True)
