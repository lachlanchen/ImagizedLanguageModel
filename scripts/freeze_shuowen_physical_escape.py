"""Apply the fitted image escape law on previously frozen, source-only visual states."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

from scripts.fit_seal_radical_writer import digest, encoded
from scripts.freeze_shuowen_context import OUT as OLD, MODES, verify


NATIVE = "6f81ace255cc2816d432b3b8028d2a4fb7d9c9a5aae14f94851f55f1aba10b45"
FIT = Path("models/shuowen_physical_escape/fit.json")
OUT = OLD.with_name("shuowen_physical_escape")


def apply_split(split, model, root):
    times, saved, members = [], [], set()
    with gzip.open(OLD / (split + ".emissions.jsonl.gz")) as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != {"dev":40,"test":41}[split]:
        raise ValueError("Unexpected source count")
    with ZipFile(OLD / (split + ".pixels.zip")) as original, ZipFile(root / (split + ".pixels.zip"), "x") as archive:
        def put(data, name):
            if name.split(".")[0] != sha256(data).hexdigest():
                raise ValueError("Changed native pixels")
            if name not in members:
                archive.writestr(name,data)
                members.add(name)

        for row in rows:
            out = {k:v for k,v in row.items() if k != "arms"}
            out["arms"] = {}
            timings = {}
            for key,ext in (("source",".jpg"),("context",".png"),("donor_context",".png")):
                member = row[key] + ext
                put(original.read(member), member)
            for mode in MODES:
                prev = row["arms"][mode]
                start = perf_counter()
                answer = dict(model.free(prev["state"]))
                timings[mode] = perf_counter() - start
                pixels = answer.pop("png")
                png = sha256(pixels).hexdigest()
                put(pixels,png+".png")
                old_image = original.read(prev["png"]+".png")
                put(old_image,prev["png"]+".png")
                out["arms"][mode] = dict(**answer,png=png,original_png=prev["png"],
                                         original_bits=prev["bits"], state_sha256=sha256(encoded(prev["state"])).hexdigest(),
                                         identical_output=pixels==old_image and answer["stop"]==prev["stop"]
                                         and answer["body_keys"]==prev["body_keys"] and answer["gloss"]==prev["gloss"])
            times.append(timings)
            saved.append(out)
    (root / (split + ".emissions.jsonl.gz")).write_bytes(
        gzip.compress(b"".join(encoded(r)+b"\n" for r in saved), mtime=0))
    return times


def main(fit_pin):
    if OUT.exists():
        raise FileExistsError(OUT)
    bindings = {str(FIT):fit_pin, str(OLD / "freeze.json"):NATIVE}
    verify(bindings)
    for manifest in (FIT,OLD / "freeze.json"):
        doc = json.loads(manifest.read_bytes())
        for name,pin in doc["files"].items():
            bindings[str(manifest.parent / name)] = pin
        for name,pin in doc.get("bindings",{}).items():
            if name in bindings and bindings[name] != pin:
                raise ValueError("Conflicting input " + name)
            bindings[name] = pin
    for name in ("references/shuowen_physical_escape_protocol.md","ilm/shuowen_physical_escape.py",
                 "scripts/freeze_shuowen_physical_escape.py"):
        bindings.setdefault(name,digest(name))
    verify(bindings)
    from ilm.shuowen_physical_escape import Model
    start, cpu = perf_counter(), process_time()
    model = Model.load()
    restore = perf_counter()-start
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp) / OUT.name
        root.mkdir()
        times = {s:apply_split(s,model,root) for s in ("dev","test")}
        cost = dict(restore_seconds=restore, cases_seconds=times, wall_seconds=perf_counter()-start,
                    cpu_seconds=process_time()-cpu, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    scope="frozen optical and quotation states to free answers, including native rendering")
        (root / "cost.json").write_bytes(encoded(cost)+b"\n")
        verify(bindings)
        (root / "freeze.json").write_bytes(encoded(dict(bindings=bindings,files={f.name:digest(f) for f in root.iterdir()},
                                                         counts={s:len(v) for s,v in times.items()}))+b"\n")
        root.rename(OUT)
    print(digest(OUT / "freeze.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    main(parser.parse_args().fit)
