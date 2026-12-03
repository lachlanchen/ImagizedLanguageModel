"""Freeze all paired development emissions, from native source PNGs, before any reference join."""

import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZipInfo

import torch
from ilm.visual_lm import usage_writer as motor, kaikki_lexical
from scripts import write_visual_usage as cli
from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = cli.ROOT
PUBLIC = ROOT / "references/evidence/visual_usage_writer"
WORK = ROOT / "artifacts/visual_usage_writer"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def fit_paths(bindings):
    """Canonicalize fit receipts, including the original absolute preparation path."""
    suffix = data.RECEIPT.relative_to(ROOT).parts
    paths = {}
    for name, value in bindings.items():
        path = Path(name)
        if ".." in path.parts:
            raise ValueError(f"Parent traversal in fit binding {name}")
        if not path.is_absolute():
            path = ROOT / path
        elif not path.is_relative_to(ROOT):
            if path.parts[-len(suffix) :] != suffix:
                raise ValueError(f"Unrecognized external fit path {name}")
            path = data.RECEIPT
        if paths.setdefault(path, value) != value:
            raise ValueError(f"Conflicting fit bindings for {path}")
    return paths


def authenticate(model, lexical, preparation_sha, writer_sha, lexical_sha):
    lexfit = lexical.parent / "fit.json"
    network = model / "fit.json"
    pins = {data.RECEIPT: preparation_sha, network: writer_sha, lexfit: lexical_sha}
    for p, h in pins.items():
        if digest(p) != h:
            raise ValueError(f"Changed release receipt {p}")
    corpus, trained, baseline = [
        json.loads(p.read_bytes()) for p in (data.RECEIPT, network, lexfit)
    ]
    if (
        not corpus["enough_dev"]
        or trained["steps"] != 2400
        or set(trained["files"])
        != {
            "writer.safetensors",
            "architecture.json",
            "output.json",
            "ink.bin.gz",
            "training.jsonl.gz",
        }
    ):
        raise ValueError("Incomplete source or writer")
    fitted = (fit_paths(trained["pins"]), fit_paths(baseline["bindings"]))
    for fit_pins in fitted:
        if fit_pins.get(data.RECEIPT) != preparation_sha:
            raise ValueError("Weights fit on a different corpus release")
    # Only source-side development files are bound or opened here.
    for n in ("dev.sources.jsonl.gz", "characters.json", "tiles.bin.gz"):
        pins[data.PUBLIC / n] = corpus["files"][n]
    for n, h in trained["files"].items():
        pins[model / n] = h
    pins[lexical] = baseline["model_sha256"]
    for fit_pins in fitted:
        for path, value in fit_pins.items():
            if pins.setdefault(path, value) != value:
                raise ValueError(f"Inconsistent provenance for {path}")
    for p in (Path(data.__file__), Path(motor.__file__), Path(kaikki_lexical.__file__)):
        if p not in pins:
            raise ValueError(f"Missing fitted code binding {p}")
    for p, h in pins.items():
        if digest(p) != h:
            raise ValueError(f"Changed production input {p}")
    for p in (
        Path(__file__),
        Path(cli.__file__),
        ROOT / "references/kaikki_example_sense_assessment_protocol.md",
    ):
        pins[p] = digest(p)
    return {str(p.relative_to(ROOT)): h for p, h in pins.items()}, corpus["counts"][
        "dev"
    ]["selected_heads"]


class Archive:
    def __init__(self, z):
        self.z = z
        self.seen = set()

    def put(self, raw):
        h = sha256(raw).hexdigest()
        if h not in self.seen:
            self.z.writestr(ZipInfo(h + ".png"), raw)
            self.seen.add(h)
        return h


def page(row, palette, archive):
    def picture(keys):
        raw = cli.png(data.strip(keys, palette))
        if cli.native(raw)[0] != tuple(keys):
            raise ValueError("Source PNG differs from declared optical keys")
        return raw

    head = picture(row["head"])
    options = [picture(item["keys"]) for item in row["candidates"]]
    examples = [picture(item["keys"]) for item in row["examples"]]
    if (
        len(set(examples)) != len(examples)
        or len(examples) != 2
        or len(set(options)) != len(options)
        or len(options) < 2
    ):
        raise ValueError("Source pair or candidate inventory violates registration")
    case = dict(id=row["id"], head=archive.put(head))
    for k, surfaces in (("candidates", options), ("examples", examples)):
        case[k] = [
            dict(id=item["id"], png=archive.put(raw))
            for item, raw in zip(row[k], surfaces, strict=True)
        ]
    return case, [(head, example, options) for example in examples]


def evaluate_batch(writer, batch, archive):
    output = writer.evaluate([request for _, requests in batch for request in requests])
    for i, (case, _) in enumerate(batch):
        pair = output[2 * i : 2 * i + 2]
        base = pair[0][0]["head_only"]
        if pair[0][2] != pair[1][2] or not all(
            math.isclose(a, b, abs_tol=2e-6, rel_tol=2e-6)
            for a, b in zip(base, pair[1][0]["head_only"], strict=True)
        ):
            raise ValueError(
                "Source-insensitive head score/output depends on the example"
            )
        for query, (scores, free, blind) in zip(case["examples"], pair, strict=True):
            scores = dict(
                scores,
                head_only=base,
                calibrated=[
                    a - b for a, b in zip(scores["conditional"], base, strict=True)
                ],
            )
            if set(scores) != {
                "conditional",
                "calibrated",
                "lexical",
                "head_only",
            } or any(
                len(s) != len(case["candidates"]) or not all(map(math.isfinite, s))
                for s in scores.values()
            ):
                raise ValueError("Incomplete or nonfinite candidate scores")
            choices = {
                arm: max(range(len(vals)), key=vals.__getitem__)
                for arm, vals in scores.items()
            }
            choices["first"] = 0
            query.update(
                scores=scores,
                choices={
                    a: dict(index=j, png=case["candidates"][j]["png"])
                    for a, j in choices.items()
                },
                free={
                    a: dict(png=archive.put(raw), length=length, stop=stop)
                    for a, (raw, stop, length) in (
                        ("conditioned", free),
                        ("head_only", blind),
                    )
                },
            )


def emit(stage, writer, sources, palette, heads_per_batch, expected_heads):
    if heads_per_batch <= 0:
        raise ValueError("Batch size must be positive")
    cases = []
    batch = []
    heads = set()
    with ZipFile(stage / "pixels.zip", "w") as z:
        archive = Archive(z)
        for r in sources:
            c, requests = page(r, palette, archive)
            if c["head"] in heads:
                raise ValueError("Repeated native head")
            heads.add(c["head"])
            cases.append(c)
            batch.append((c, requests))
            if len(batch) == heads_per_batch:
                evaluate_batch(writer, batch, archive)
                batch.clear()
        if batch:
            evaluate_batch(writer, batch, archive)
    if len(cases) != expected_heads or len({c["id"] for c in cases}) != expected_heads:
        raise ValueError("Incomplete source roster")
    return dict(cases=cases, pngs=len(archive.seen))


def main(args):
    torch.set_num_threads(args.threads)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "freeze.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins, n = authenticate(
            cli.MODEL,
            cli.LEXICAL,
            args.preparation_sha256,
            args.writer_fit_sha256,
            args.lexical_fit_sha256,
        )
        if not PUBLIC.exists():
            placement = nullcontext()
            if torch.device(args.device).type == "cuda":
                if torch.device(args.device).index not in (None, 0):
                    raise ValueError(
                        "GPU freeze requires the existing GPU0 priority claim"
                    )
                from scripts.train_visual_usage import gpu_claim

                placement = gpu_claim()
            with placement, TemporaryDirectory(dir=PUBLIC.parent) as tmp:
                stage = Path(tmp) / "release"
                stage.mkdir()
                start = monotonic()
                writer = cli.PageWriter(
                    *motor.Writer.load(cli.MODEL, args.device),
                    kaikki_lexical.Baseline.load(cli.LEXICAL),
                )
                result = emit(
                    stage,
                    writer,
                    data.dev_sources(),
                    data.palette(),
                    args.heads_per_batch,
                    n,
                )
                result.update(
                    device=str(writer.net.emb.weight.device),
                    threads=torch.get_num_threads(),
                    heads_per_batch=args.heads_per_batch,
                    seconds=monotonic() - start,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    torch_version=torch.__version__,
                )
                save(stage / "emissions.json", result)
                files = {k: digest(stage / k) for k in ("emissions.json", "pixels.zip")}
                save(stage / "freeze.json", dict(files=files, bindings=pins, heads=n))
                stage.rename(PUBLIC)
        seal = json.loads((PUBLIC / "freeze.json").read_bytes())
        if (
            seal["bindings"] != pins
            or seal["heads"] != n
            or seal["files"]
            != {n: digest(PUBLIC / n) for n in ("emissions.json", "pixels.zip")}
        ):
            raise ValueError("Existing frozen panel differs from its bindings")
        print("Verified complete freeze", digest(PUBLIC / "freeze.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("preparation-sha256", "writer-fit-sha256", "lexical-fit-sha256"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--heads-per-batch", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1 or args.heads_per_batch < 1:
        p.error("Positive thread and batch sizes are required")
    main(args)
