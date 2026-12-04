"""Deployment replay of both counted canvas modes and the original ordered writer."""

import argparse
import gzip
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm import definition_count as words
from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as data
from scripts.etym import masked_count_definition_data as sources
from scripts.replay_definition_count_cli import fingerprint, manifest, run, write_json

ROOT = data.ROOT
PUB = ROOT / "references/evidence"
NATIVE = PUB / "masked_count_definition"
CANVAS = ROOT / "models/masked_count_definition"
AR = ROOT / "models/full_definition_count"
AR_FIT = "27333c69e90fbd255051ef68635556e4069557063692df02825ca2a9c91bc9b1"
AR_FREEZE = "d140647ed91263480d9c8e7fe78a308a1245cf19fd2d1f2ab7183888987ee442"
MODES = ("infill", "left", "autoregressive")


def worker():
    """Run in a fresh interpreter whose working directory is the deployed bundle."""
    from hashlib import sha256
    import json
    from pathlib import Path
    import resource
    import sys
    from time import perf_counter
    import os

    mode = sys.argv[1]
    root = Path.cwd().resolve()
    reads = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if not path.is_absolute():
                path = root / path
            if path.is_relative_to(root) and path.relative_to(root).parts[:1] in (
                ("models",),
                ("data",),
                ("datasets",),
            ):
                reads.add(str(path.relative_to(root)))

    sys.addaudithook(audit)
    if mode == "autoregressive":
        from scripts import define_counted_word as cli

        start = perf_counter()
        model = cli.language.Model.load(
            root / "models/full_definition_count", "ordered"
        )
    elif mode == "staged_ar":
        from scripts import write_sparse_count_definition as cli

        start = perf_counter()
        model = cli.SparseModel.load(root / "models/full_definition_count", "ordered")
    else:
        from scripts import write_masked_count_definition as cli
        from ilm.masked_count_definition import Model

        start = perf_counter()
        model = Model.load(root / "models/masked_count_definition")
    load = perf_counter() - start
    cases = []
    for name in sys.argv[2:]:
        path = Path(name)
        raw = path.read_bytes()
        # Files are named by their enrolled split and ordinal. Repeated calls
        # measure two prespecified examples only, after their first emission.
        count = 4 if path.stem in {"dev-0", "test-0"} else 1
        times = []
        result = None
        for _ in range(count):
            start = perf_counter()
            rec = (
                model.predict(raw)
                if mode in ("autoregressive", "staged_ar")
                else model.predict(raw, mode)
            )
            elapsed = perf_counter() - start
            blob = rec.pop("png")
            rec["png"] = sha256(blob).hexdigest()
            if result is not None and rec != result:
                raise ValueError("Inconsistent repeated prediction")
            result = rec
            times.append(elapsed)
        cases.append(dict(source=sha256(raw).hexdigest(), result=result, times=times))
    project = set()
    external = set()
    foreign = []
    for modname, mod in tuple(sys.modules.items()):
        fn = getattr(mod, "__file__", None)
        if not fn:
            continue
        path = Path(fn).resolve()
        if path.is_relative_to(root) and path.is_file():
            project.add(str(path.relative_to(root)))
        elif modname.split(".")[0] in ("scripts", "ilm"):
            foreign.append(modname)
        elif "site-packages" in path.parts:
            external.add(modname.split(".")[0])
    print(
        json.dumps(
            dict(
                project=sorted(project),
                reads=sorted(reads),
                foreign=foreign,
                external=sorted(external),
                load_s=load,
                cases=cases,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


def check_surface(record, raw):
    text = ink.read_answer(raw)
    data.check(
        record["png"] == data.digest(raw)
        and ink.answer(text) == raw
        and record["text"] == text
        and record["length"] == len(text.split()),
        "Different answer bytes, words or length",
    )


def check_trace(mode, rec, length_counts, affix):
    # Integer numerator for (n_affix + 8 * n_all/N_all) / (N_affix + 8).
    # Shortest length on ties. This uses the frozen length histograms only.
    prior = length_counts[""]
    local = length_counts.get(affix, {})
    summed = sum(prior.values())
    weights = [summed * local.get(n, 0) + 8 * prior.get(n, 0) for n in range(1, 48)]
    width = weights.index(max(weights)) + 1
    probability = weights[width - 1] / sum(weights)
    trace = rec["trace"]
    data.check(
        rec["stop"] == "length_complete"
        and width == rec["planned_length"] == rec["length"] == len(trace)
        and abs(probability - rec["length_probability"]) < 1e-12,
        "Incorrect planned width or stop",
    )
    positions = [step["position"] for step in trace]
    data.check(
        sorted(positions) == list(range(width))
        and (mode != "left" or positions == list(range(width))),
        "Missing/repeated position or nonsequential left fill",
    )
    native = [words.key(w).hex() for w in rec["text"].split()]
    data.check(
        all(
            step["key"] == native[step["position"]]
            and 0 < step["probability"] <= 1 + 1e-14
            for step in trace
        ),
        "Word or probability differs from final canvas",
    )
    return dict(width=width, nonleft_order=positions != sorted(positions))


def check_ar(rec):
    n = rec["length"]
    data.check(
        0 <= n <= 48 and rec["stop"] == ("cap" if n == 48 else "eos" if n else "empty"),
        "AR stop/length differs",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument(
        "--output", type=Path, default=PUB / "masked_count_definition_cli"
    )
    a = parser.parse_args()
    out = a.output.resolve()
    if out.exists():
        parser.error("Choose a new output directory")
    affinity = sorted(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    lim = (cg / "memory.max").read_text().strip()
    data.check(
        len(affinity) == 1
        and lim.isdigit()
        and int(lim) <= 2 * 1024**3
        and (cg / "memory.swap.max").read_text().strip() == "0",
        "Expected one CPU, 2 GiB or less and zero swap",
    )
    start = perf_counter()
    fit = manifest(CANVAS / "fit.json", a.fit_sha)
    seal = manifest(NATIVE / "freeze.json", a.freeze_sha)
    data.check(
        seal["bindings"].get(str((CANVAS / "fit.json").relative_to(ROOT))) == a.fit_sha,
        "Fit not bound to release",
    )
    prior = manifest(AR / "fit.json", AR_FIT)
    ar_release = data.read(PUB / "full_definition_count/freeze.json", AR_FREEZE)
    for item in (
        "scripts/define_counted_word.py",
        "scripts/full_definition_count.py",
        "ilm/definition_count.py",
        "ilm/derivative_ink.py",
        "models/full_definition_count/fit.json",
        "models/full_definition_count/ordered.json.gz",
    ):
        data.check(
            data.sha(ROOT / item) == ar_release["bindings"][item],
            "Original dense AR implementation or state changed",
        )
    with gzip.open(CANVAS / "counts.json.gz") as f:
        length_counts = {scope: dict(pairs) for scope, pairs in json.load(f)["lengths"]}
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(
        dir=ROOT / "artifacts"
    ) as work:
        stage = Path(tmp) / "release"
        stage.mkdir()
        scratch = Path(work)
        srcdir = scratch / "inputs"
        srcdir.mkdir()
        with gzip.open(NATIVE / "emissions.jsonl.gz") as f:
            rows = list(map(json.loads, f))
        data.check(
            len(rows) == 48 and len({r["id"] for r in rows}) == 48,
            "Unexpected release size",
        )
        emitted = {r["id"]: r for r in rows}
        cases = {}
        expected = {}
        with ZipFile(NATIVE / "pixels.zip") as pixels:
            for split in ("dev", "test"):
                for ordinal, src in enumerate(sources.inputs(split)):
                    r = emitted[src["id"]]
                    data.check(
                        all(
                            src[k] == r[k]
                            for k in ("source", "group", "split", "ordinal", "id")
                        )
                        and ordinal == src["ordinal"],
                        "Source order or binding differs",
                    )
                    png = pixels.read(src["source"] + ".png")
                    fields = {k: src[k] for k in ink.FIELDS}
                    data.check(
                        png == src["png"] == ink.source(**fields)
                        and ink.read_source(png) == fields,
                        "Original input differs",
                    )
                    k = f"{split}-{ordinal}"
                    (srcdir / (k + ".png")).write_bytes(png)
                    if ordinal == 0:
                        (stage / split).mkdir()
                        (stage / split / "source.png").write_bytes(png)
                    cases[k] = dict(
                        id=r["id"],
                        group=r["group"],
                        source=r["source"],
                        split=split,
                        ordinal=ordinal,
                        arms={},
                    )
                    expected[k] = {}
                    for mode in MODES:
                        rec = r["arms"][mode]
                        raw = pixels.read(rec["png"] + ".png")
                        check_surface(rec, raw)
                        extra = {}
                        if mode == "autoregressive":
                            check_ar(rec)
                        else:
                            extra = check_trace(
                                mode,
                                rec,
                                length_counts,
                                words.key(fields["affix"]).hex(),
                            )
                        cases[k]["arms"][mode] = dict(
                            png=rec["png"],
                            length=rec["length"],
                            stop=rec["stop"],
                            **extra,
                        )
                        expected[k][mode] = dict(record=rec, raw=raw)
                    data.check(
                        r["arms"]["infill"]["planned_length"]
                        == r["arms"]["left"]["planned_length"],
                        "Unequal canvas widths",
                    )
        data.check(
            len(cases) == 48
            and all(f"{s}-{n}" in cases for s in ("dev", "test") for n in range(24)),
            "Missing ordinal",
        )
        deployment = {}
        program = inspect.getsource(worker) + "\nworker()\n"
        names = [str(srcdir / (k + ".png")) for k in cases]
        for mode in (*MODES, "staged_ar"):
            arm = "autoregressive" if mode == "staged_ar" else mode
            prog = [sys.executable, "-c", program, mode]
            discovery, _ = run([*prog, names[0]], ROOT, env)
            bundle = scratch / mode
            for name in set(discovery["project"]) | set(discovery["reads"]):
                dest = bundle / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(ROOT / name, dest)
            result, _ = run([*prog, *names], bundle, env)
            data.check(
                result["project"] == discovery["project"]
                and result["reads"] == discovery["reads"]
                and not result["foreign"],
                "Bundle imported outside checkout",
            )
            paths = fingerprint(
                [ROOT / n for n in result["project"] + result["reads"]], ROOT
            )
            deployment[mode] = dict(
                files=paths,
                bytes=sum(x["bytes"] for x in paths.values()),
                external=result["external"],
                rss_kib=result["rss_kib"],
                restore_s=result["load_s"],
                observed_assets=result["reads"],
            )
            for (k, c), obs in zip(cases.items(), result["cases"], strict=True):
                want = expected[k][arm]
                data.check(
                    obs["source"] == c["source"] and obs["result"] == want["record"],
                    "Restored model disagrees with archived result",
                )
                timing = c.setdefault("timings", {}).setdefault(mode, {})
                timing["first_s"] = obs["times"][0]
                if c["ordinal"] != 0:
                    continue
                directory = stage / c["split"] / mode
                cmd = [sys.executable, "-m"]
                if mode == "autoregressive":
                    cmd.append("scripts.define_counted_word")
                elif mode == "staged_ar":
                    cmd.extend(
                        ["scripts.write_sparse_count_definition", "--model", "full"]
                    )
                else:
                    cmd.extend(
                        ["scripts.write_masked_count_definition", "--mode", mode]
                    )
                cmd.extend([str(srcdir / (k + ".png")), "--out-dir", str(directory)])
                rss = scratch / "rss"
                cli, cold = run(
                    ["/usr/bin/time", "-f", "%M", "-o", str(rss), *cmd], bundle, env
                )
                data.check(
                    cli == json.loads((directory / "answer.json").read_bytes())
                    and (directory / "answer.png").read_bytes() == want["raw"],
                    "Different fresh CLI JSON or PNG",
                )
                data.check(
                    all(
                        cli[field] == v
                        for field, v in want["record"].items()
                        if field != "png"
                    )
                    and cli[
                        "input_sha256" if arm == "autoregressive" else "image_sha256"
                    ]
                    == c["source"]
                    and cli["answer_sha256"] == want["record"]["png"],
                    "Different fresh CLI fields",
                )
                if arm == "autoregressive":
                    data.check(
                        (directory / "page.png").read_bytes()
                        == (stage / c["split"] / "source.png").read_bytes(),
                        "Different AR page",
                    )
                timing.update(
                    cold_s=cold, rss_kib=int(rss.read_text()), warm_s=obs["times"][1:]
                )
        shutil.copyfile(
            data.PUBLIC / "WORDNET-LICENSE.txt", stage / "WORDNET-LICENSE.txt"
        )
        result = dict(
            fit_sha256=a.fit_sha,
            freeze_sha256=a.freeze_sha,
            ar_fit_sha256=AR_FIT,
            original_ar_release_sha256=AR_FREEZE,
            code_sha256=data.sha(Path(__file__)),
            helper_sha256=data.sha(ROOT / "scripts/replay_definition_count_cli.py"),
            files=fingerprint([p for p in stage.rglob("*") if p.is_file()], stage),
            cases=cases,
            deployment=deployment,
            fit_files=len(fit["files"]),
            ar_files=len(prior["files"]),
            release_files=len(seal["files"]),
            affinity=affinity,
            limit_bytes=int(lim),
            swap_max=0,
            elapsed_s=perf_counter() - start,
        )
        write_json(stage / "replay.json", result)
        stage.rename(out)
    print(data.sha(out / "replay.json"))


if __name__ == "__main__":
    main()
