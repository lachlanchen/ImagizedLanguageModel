"""Freeze fitted-state predictions on both complete, original mask-and-photograph rosters."""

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

OUT = Path("references/evidence/shuowen_context_reading")
PREP = Path("references/evidence/shuowen_usage_data/preparation.json")
FIT = Path("models/shuowen_context_reader/fit.json")
PANEL = Path("references/evidence/shuowen_context_assessment/reservation.json")
MODES = ("ordered","bag","image","exchanged","context")


def verify(pin_map):
    for path,pin in pin_map.items():
        if digest(path) != pin:
            raise ValueError(f"Changed dependency {path}")


def split_release(root, model, split):
    from scripts.etym import shuowen_usage_data as usage

    rows = list(usage.inputs(split))
    expected = {"dev":40,"test":41}[split]
    if len(rows) != expected or len({r["group"] for r in rows}) != expected:
        raise ValueError("Incomplete family roster")
    timings, records, members = [], [], set()
    with ZipFile(root / (split + ".pixels.zip"), "x") as archive:
        def save(raw, pin, extension):
            if raw is None and pin is None:
                return
            if sha256(raw).hexdigest() != pin:
                raise ValueError("Different image bytes")
            member = pin + extension
            if member not in members:
                archive.writestr(member, raw)
                members.add(member)

        for i, row in enumerate(rows):
            donor = rows[(i+1) % len(rows)]
            record = {k:row[k] for k in ("id","group","ordinal","split","source","context")}
            save(row["jpeg"], row["source"], ".jpg")
            save(row["context_png"], row["context"], ".png")
            record.update(donor_id=donor["id"], donor_context=donor["context"], arms={})
            case_time = {}
            for mode in MODES:
                cue = donor if mode == "exchanged" else row
                begin = perf_counter()
                state = model.features(row["jpeg"], cue["context_png"], mode=mode)
                answer = dict(model.free(state))
                raw = answer.pop("png")
                key = sha256(raw).hexdigest()
                case_time[mode] = perf_counter()-begin
                save(raw, key, ".png")
                record["arms"][mode] = dict(**answer, state=state, png=key)
            records.append(record)
            timings.append(case_time)
    packed = b"".join(encoded(row) + b"\n" for row in records)
    (root / (split + ".emissions.jsonl.gz")).write_bytes(gzip.compress(packed,mtime=0))
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--reservation", required=True)
    parser.add_argument("--bind", nargs=2, action="append", default=[], metavar=("FILE","SHA256"))
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    pins = {str(FIT):args.fit, str(PREP):args.data, str(PANEL):args.reservation}
    for name, pin in args.bind:
        if name in pins and pin != pins[name]:
            raise ValueError(f"Conflicting binding for {name}")
        pins[name] = pin
    verify(pins)
    fit = json.loads(FIT.read_bytes())
    for name, pin in fit["bindings"].items():
        if name in pins and pin != pins[name]:
            raise ValueError(f"Conflicting fitted dependency {name}")
        pins[name] = pin
    for name, pin in fit["files"].items():
        pins[str(FIT.parent / name)] = pin
    for name in ("references/shuowen_context_reader_protocol.md", "ilm/shuowen_context_reader.py",
                 "scripts/read_seal_in_context.py", "scripts/freeze_shuowen_context.py"):
        pins.setdefault(name, digest(name))
    verify(pins)
    from ilm.shuowen_context_reader import Model

    clock, cpu = perf_counter(), process_time()
    model = Model.load()
    restore = perf_counter()-clock
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp) / OUT.name
        root.mkdir()
        timings = {s:split_release(root,model,s) for s in ("dev","test")}
        cost = dict(restore_seconds=restore, cases_seconds=timings, cpu_seconds=process_time()-cpu,
                    wall_seconds=perf_counter()-clock, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (root / "cost.json").write_bytes(encoded(cost)+b"\n")
        verify(pins)
        receipt = dict(bindings=pins, files={p.name:digest(p) for p in root.iterdir()},
                       counts={s:len(ts) for s,ts in timings.items()}, radicals=list(model.radicals))
        (root / "freeze.json").write_bytes(encoded(receipt)+b"\n")
        root.rename(OUT)
    print(digest(OUT / "freeze.json"))


if __name__ == "__main__":
    main()
