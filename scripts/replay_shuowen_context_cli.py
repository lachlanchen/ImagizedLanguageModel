"""Check native CLI, candidate scoring and exchanged-quotation replay without labels."""
import argparse
import gzip
from hashlib import sha256
import inspect
from itertools import islice
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from scripts.replay_seal_radical_cli import check, digest, process


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
NATIVE = EVIDENCE / "shuowen_context_reading"
DATA = EVIDENCE / "shuowen_usage_data"
PIN = "6f81ace255cc2816d432b3b8028d2a4fb7d9c9a5aae14f94851f55f1aba10b45"
FIT = "eb10ea69b055152a88151b9dcec25b1dcf2ed602bf91b6f5707cfa1645ed20d5"
ARMS = ("ordered", "bag", "image", "context")


def warm_worker():
    """This function is executed from a source string inside the isolated bundle."""
    from hashlib import sha256
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import resource
    import sys
    from time import perf_counter

    bundle = Path.cwd()
    reads = set()

    def on_open(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(bundle / "models"):
                reads.add(str(p.relative_to(bundle)))

    sys.addaudithook(on_open)
    from scripts.read_seal_in_context import candidate_cells
    from ilm.shuowen_context_reader import Model

    start = perf_counter()
    model = Model.load()
    load = perf_counter() - start
    source_root = Path(sys.argv[1])
    cases = {}
    for split in ("dev", "test"):
        base = source_root / split
        jpg = (base / "source.jpg").read_bytes()
        quote = (base / "quote.png").read_bytes()
        donor = (base / "donor_quote.png").read_bytes()
        records = {}
        for mode in ("ordered", "bag", "image", "context", "exchanged"):
            input_cue = donor if mode == "exchanged" else quote
            times = []
            score_times = []
            for i in range(6):
                start = perf_counter()
                state = model.features(jpg, input_cue, mode)
                answer = model.free(state)
                times.append(perf_counter() - start)
                raw = answer.pop("png")
                start = perf_counter()
                bits = model.score(state, candidate_cells(raw, model.ink.keys["也"]))
                score_times.append(perf_counter() - start)
                record = dict(**answer, png=sha256(raw).hexdigest(), state=state)
                if bits != answer["bits"] or (i and first != record):
                    raise ValueError("Warm records or candidate score changed")
                if not i:
                    first = record
            records[mode] = dict(record=first, free_s=times[1:], score_s=score_times[1:])
        cases[split] = records
    code = []
    for name, module in tuple(sys.modules.items()):
        if name == "ilm" or name.startswith(("ilm.", "scripts.")):
            f = getattr(module, "__file__", None)
            if f:
                code.append(str(Path(f).resolve().relative_to(bundle)))
    print(json.dumps(dict(cases=cases, restore_s=load, project_code=sorted(code),
                          model_reads=sorted(reads), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          torch_imported="torch" in sys.modules, python=sys.version.split()[0],
                          packages={n:importlib.metadata.version(n) for n in ("numpy","pillow","safetensors")})))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=EVIDENCE / "shuowen_context_cli")
    out = ap.parse_args().out.resolve()
    check(not out.exists(), "Output exists")
    started = perf_counter()
    cpus = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    limits = {k:(cg/k).read_text().strip() for k in ("cpu.max", "memory.max", "memory.swap.max")}
    check(len(cpus) == 1 and int(limits["memory.max"]) <= 2**31 and limits["memory.swap.max"] == "0", limits)
    check(digest(NATIVE/"freeze.json") == PIN, "Foreign native seal")
    seal = json.loads((NATIVE/"freeze.json").read_bytes())
    for base, key in ((ROOT, "bindings"), (NATIVE, "files")):
        for n, expected in seal[key].items():
            check(digest(base/n) == expected, n)
    check(seal["bindings"]["models/shuowen_context_reader/fit.json"] == FIT, "Foreign fit")
    prep = json.loads((DATA/"preparation.json").read_bytes())
    env = {**os.environ, "CUDA_VISIBLE_DEVICES":"", "PYTHONDONTWRITEBYTECODE":"1",
           "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    env.pop("PYTHONPATH", None)
    # Only the shared encoder is deployed from the older lexical reader.
    paths = {name for name in seal["bindings"] if name.startswith(("ilm/", "models/"))
             and not name.startswith("models/seal_radical_writer/")}
    paths.update(("scripts/read_seal_in_context.py", "ilm/__init__.py"))
    archive = ROOT / "artifacts/shuowen_codh_source/TE00039.zip"
    check(digest(archive) == prep["archive_sha256"], "CODH archive changed")
    check(digest(DATA/"contexts.zip") == prep["files"]["contexts.zip"], "Quotation archive changed")
    cases = {}
    with TemporaryDirectory() as tmpdir, TemporaryDirectory(dir=out.parent) as staged:
        tmp = Path(tmpdir)
        bundle = tmp/"deploy"
        root = Path(staged)/"result"
        root.mkdir()
        for name in paths:
            src, dst = ROOT/name, bundle/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                dst.write_bytes(src.read_bytes())
        with ZipFile(archive) as publisher, ZipFile(DATA/"contexts.zip") as quotes:
            for split in ("dev", "test"):
                base = root/split
                base.mkdir()
                source_path = DATA/f"{split}.sources.jsonl.gz"
                check(digest(source_path) == prep["files"][source_path.name], "Foreign source roster")
                with gzip.open(source_path, "rt") as file:
                    first, donor = map(json.loads, islice(file, 2))
                with gzip.open(NATIVE/f"{split}.emissions.jsonl.gz", "rt") as file:
                    row = json.loads(next(file))
                check(first["ordinal"] == 0 and donor["ordinal"] == 1 and
                      all(row[k] == first[k] for k in ("id","source","split","ordinal","context","group"))
                      and row["donor_id"] == donor["id"] and row["donor_context"] == donor["context"]
                      and first["group"] != donor["group"], "Wrong first source or exchange")
                case = dict(id=first["id"], source=first["source"], context=first["context"],
                            donor_id=donor["id"], donor_context=donor["context"], arms={})
                with ZipFile(NATIVE/f"{split}.pixels.zip") as released:
                    for name, address, blob in (
                        ("source.jpg", first["source"], publisher.read(first["id"])),
                        ("quote.png", first["context"], quotes.read(first["context"]+".png")),
                        ("donor_quote.png", donor["context"], quotes.read(donor["context"]+".png")),
                    ):
                        check(sha256(blob).hexdigest() == address and
                              released.read(address+Path(name).suffix) == blob, name)
                        (base/name).write_bytes(blob)
                    for mode in ARMS:
                        target = row["arms"][mode]
                        output = base/mode
                        expected = dict(**target, mode=mode, source=first["source"], context=first["context"])
                        timings = {}
                        for with_candidate in (False, True):
                            dest = tmp/"with_candidate" if with_candidate else output
                            command = [sys.executable, "-m", "scripts.read_seal_in_context", str(base/"source.jpg"),
                                       str(base/"quote.png"), "--mode", mode, "--out-dir", str(dest)]
                            if with_candidate:
                                command.extend(("--candidate-png", str(output/"answer.png")))
                                expected["candidates"] = [{"png":target["png"], "bits":target["bits"]}]
                            payload, seconds = process(["/usr/bin/time","-f","%M","-o",str(tmp/"rss"),*command], bundle, env)
                            record_file = dest/"answer.json"
                            check(json.loads(record_file.read_bytes()) == expected, (split,mode,"full JSON"))
                            check(json.loads(payload) == {k:v for k,v in expected.items() if k!="state"}, "stdout")
                            check((dest/"answer.png").read_bytes() == released.read(target["png"]+".png"), "free PNG")
                            name = "with_self_candidate" if with_candidate else "free"
                            timings[name] = dict(seconds=seconds, peak_rss_kib=int((tmp/"rss").read_text()))
                            if with_candidate:
                                # Store the supplemental score once. All other returned fields equal answer.json.
                                save(output/"candidate.json", expected["candidates"])
                        case["arms"][mode] = dict(cold=timings, gloss=target["gloss"], png=target["png"],
                                                  stop=target["stop"], bits=target["bits"])
                    (base/"exchanged").mkdir()
                    exchanged = row["arms"]["exchanged"]
                    (base/"exchanged/answer.png").write_bytes(released.read(exchanged["png"]+".png"))
                    case["arms"]["exchanged"] = {k:exchanged[k] for k in ("gloss","png","stop","bits")}
                cases[split] = case
        program = inspect.getsource(warm_worker) + "\nwarm_worker()"
        payload, _ = process([sys.executable, "-c", program, str(root)], bundle, env)
        warm = json.loads(payload)
        for split, data in warm.pop("cases").items():
            with gzip.open(NATIVE/f"{split}.emissions.jsonl.gz","rt") as f:
                arms = json.loads(next(f))["arms"]
            for mode, values in data.items():
                check(values["record"] == arms[mode], (split,mode,"warm state/answer"))
                if mode == "exchanged":
                    save(root/split/"exchanged/answer.json",values["record"])
                case = cases[split]["arms"][mode]
                case.update(warm_free_s=values["free_s"], warm_candidate_s=values["score_s"],
                            median_warm_free_s=statistics.median(values["free_s"]))
        actual = set(warm["project_code"] + warm["model_reads"])
        check(actual <= paths and all(n.endswith(".LICENSE.txt") for n in paths-actual), "Deployment differs")
        check(not warm["torch_imported"], "Unexpected Torch")
        files = {n:dict(bytes=(bundle/n).stat().st_size,sha256=digest(bundle/n),opened=n in actual)
                 for n in sorted(paths)}
        example_files = {str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
        receipt = dict(native_sha256=PIN, fit_sha256=FIT, source_preparation_sha256=digest(DATA/"preparation.json"),
                       publisher_archive_sha256=prep["archive_sha256"], native_bindings=len(seal["bindings"]),
                       native_files=len(seal["files"]), cpu=cpus,limits=limits, cases=cases, warm=warm,
                       deployment=files, project_bytes=sum(v["bytes"] for v in files.values()),
                       opened_project_bytes=sum(files[k]["bytes"] for k in actual),
                       model_asset_bytes=sum(files[k]["bytes"] for k in warm["model_reads"]),
                       example_files=example_files, script_sha256=digest(Path(__file__)),
                       harness_dependency_sha256=digest(ROOT/"scripts/replay_seal_radical_cli.py"),
                       wall_s=perf_counter()-started, cgroup_peak_bytes=int((cg/"memory.peak").read_text()))
        save(root/"receipt.json", receipt)
        root.rename(out)
    print(digest(out/"receipt.json"), receipt["project_bytes"], receipt["wall_s"])


if __name__ == "__main__":
    main()
