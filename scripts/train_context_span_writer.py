"""Fit the registered one-edit writer and freeze two source-only development ledgers."""

from collections import Counter
from contextlib import ExitStack
import fcntl
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
from random import Random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import joblib
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_model
import torch

from ilm.visual_lm.context_span_writer import PARENT_HASH, SpanWriter
from ilm.visual_lm.standalone_page import (
    DEFAULT_MODEL,
    ORDER,
    answer_image,
    pack,
    unpack,
)
from ilm.visual_lm.standalone_sentence import ink_key
from scripts.etym import prepare_decontext as data
from scripts.etym import prepare_verified_decontext as training
from scripts.natural_reason_data import runs
from scripts.train_standalone_sentence import (
    ROOT,
    png,
    save,
    sequence_hash,
    source_page,
)
from scripts.write_context_span_writer import MODEL, restore

WORK = ROOT / "artifacts/context_span_writer"
PROTOCOL = ROOT / "references/visual_context_span_writer_protocol.md"
BANK = ROOT / "references/evidence/verified_decontext/bank.jsonl"
CAPACITY = ROOT / "references/evidence/standalone_copy_span_ceiling/result.json"
OLD_SHA = "cb6780c0664738e9c2fa5d85eceae58d7df3e76a4731f49ecc00ebfa89d246d0"
SEED, EPOCHS, START, COUNT = 20261204, 12, 256, 256
NAMES = ("neural", "old")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bindings():
    require(file_hash(DEFAULT_MODEL) == OLD_SHA, "Wrong shortest-gap control")
    result = dict(
        protocol_sha256=file_hash(PROTOCOL),
        reviewed_bank_sha256=file_hash(BANK),
        source_builder_sha256=file_hash(Path(data.__file__)),
        training_builder_sha256=file_hash(Path(training.__file__)),
        data_preparation_sha256=file_hash(data.PUBLIC / "preparation.json"),
        optical_parent_sha256=PARENT_HASH,
        capacity_sha256=file_hash(CAPACITY),
        runner_sha256=file_hash(Path(__file__)),
        model_code_sha256=file_hash(ROOT / "ilm/visual_lm/context_span_writer.py"),
        path_code_sha256=file_hash(ROOT / "ilm/visual_lm/span_edit_paths.py"),
    )
    require(
        result["protocol_sha256"]
        == "10cc0a39d42c7d1ce62cfa04e4afc6c44b42e3023bc1834a39e3557a6736faed",
        "Changed registered design",
    )
    require(
        result["reviewed_bank_sha256"]
        == "c3e36d46e05577b86162125d81ab2bea6f4dd9d972150a98d15f01a85eee0dd0",
        "Changed reviewed training bank",
    )
    return result


def prepare_training(net, samples, approved):
    pending = dict(approved)
    cached, unreachable = [], []
    with torch.no_grad():
        for row in samples:
            ident = row["id"]
            item = pending.pop(ident)
            (target,) = row["targets"]
            require(
                sha256(target.encode()).hexdigest() == item["target_sha256"],
                f"Wrong target {ident}",
            )
            page, palette = unpack(source_page(row))
            prepared = net.prepare(page, palette)
            words = tuple(ink_key(w) for w in runs(target))
            require(bool(words), f"Empty approved rendering at {ident}")
            if net.loss(prepared, [words]) is None:
                unreachable.append(ident)
            else:
                cached.append((ident, prepared, words))
    require(not pending, "Missing approved training rows")
    return cached, unreachable


def optimize(net, cached, epochs=EPOCHS):
    rng = Random(SEED)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.002)
    history = []
    net.train()
    for epoch in range(epochs):
        order = list(range(len(cached)))
        rng.shuffle(order)
        total = 0.0
        for index in order:
            ident, prepared, target = cached[index]
            optimizer.zero_grad(set_to_none=True)
            loss = net.loss(prepared, [target])
            require(
                loss is not None and loss.ndim == 0 and torch.isfinite(loss).item(),
                f"Invalid loss at {ident}",
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        mean = total / len(cached)
        history.append(
            dict(
                epoch=epoch + 1,
                updates=len(order),
                mean_nll=mean,
                order_sha256=sha256(
                    "\n".join(cached[i][0] for i in order).encode()
                ).hexdigest(),
            )
        )
        print(f"Epoch {epoch+1}: {len(order)} updates, mean NLL {mean:.5f}", flush=True)
    return history


def ensure_fit(pins):
    if not MODEL.exists():
        require(not (WORK / "fit.json").exists(), "Fit receipt exists without weights")
        started = monotonic()
        torch.manual_seed(SEED)
        net = SpanWriter.from_parent()
        approved = {
            r["id"]: r
            for r in map(json.loads, BANK.read_bytes().splitlines())
            if r["accepted"]
        }
        require(len(approved) == 287, "Expected all 287 approved pairs")
        cached, unreachable = prepare_training(net, training.samples("train"), approved)
        by_class = Counter(approved[ident]["category"] for ident, _, _ in cached)
        census = json.loads(CAPACITY.read_bytes())
        require(
            census["bank_sha256"] == pins["reviewed_bank_sha256"],
            "Wrong capacity census",
        )
        for category, group in (("DONE", "changed"), ("UNNECESSARY", "identity")):
            require(
                by_class[category]
                == census["summaries"][group]["cumulative_edit_ceiling"][1],
                f"One-edit capacity mismatch for {category}",
            )
        history = optimize(net, cached)
        fit = dict(
            **pins,
            approved=len(approved),
            reachable=len(cached),
            reachable_by_category=dict(by_class),
            unreachable_ids=unreachable,
            epochs=history,
            updates=sum(h["updates"] for h in history),
            seed=SEED,
            optimizer="AdamW",
            learning_rate=0.002,
            gradient_clip=1.0,
            trainable_parameters=sum(
                p.numel() for p in net.parameters() if p.requires_grad
            ),
            seconds=monotonic() - started,
        )
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=MODEL.parent) as tmp:
            weights = Path(tmp) / "model.safetensors"
            save_model(
                net, str(weights), metadata={"fit": json.dumps(fit, sort_keys=True)}
            )
            restored = restore(weights).state_dict()
            require(
                all(torch.equal(t, restored[k]) for k, t in net.state_dict().items()),
                "State restore mismatch",
            )
            weights.replace(MODEL)
    with safe_open(str(MODEL), framework="pt", device="cpu") as f:
        fit = json.loads(f.metadata()["fit"])
    require(
        all(fit.get(k) == v for k, v in pins.items()),
        "Existing fit has different bindings",
    )
    fit["weights_sha256"] = file_hash(MODEL)
    path = WORK / "fit.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == fit, "Changed training receipt")
    else:
        with TemporaryDirectory(dir=WORK) as tmp:
            receipt = Path(tmp) / "fit.json"
            save(receipt, fit)
            receipt.replace(path)
    return fit


def shortlist(answer, candidates, identity):
    sequences = list(dict.fromkeys(tuple(candidate) for candidate in candidates))
    require(
        tuple(answer) in sequences and tuple(identity) in sequences,
        "Shortlist omits winner or identity",
    )
    return sequences, sorted(sequence_hash(seq) for seq in sequences)


def read_page(archive, name):
    with Image.open(BytesIO(archive.read(name))) as im:
        return unpack(im)


@torch.inference_mode()
def generate(panel, stage, net, old, old_literals):
    rows = {name: [] for name in NAMES}
    with ExitStack() as stack:
        archives = {}
        for name in NAMES:
            (stage / name).mkdir()
            archives[name] = stack.enter_context(
                ZipFile(stage / name / "pixels.zip", "w")
            )
        exchanges = stack.enter_context(ZipFile(stage / "exchanged_inputs.zip", "w"))
        for i, source in enumerate(panel):
            item = dict(id=source["id"], status="ok")
            try:
                im = source_page(source)
                unpack(im)
            except ValueError as exc:
                item.update(status="unrenderable", reason=str(exc))
            else:
                source_blob = png(im)
                member = f"{i:03d}/source.png"
                item.update(
                    source=member, source_sha256=sha256(source_blob).hexdigest()
                )
                for archive in archives.values():
                    archive.writestr(member, source_blob)
            for name in NAMES:
                rows[name].append(item.copy())
        pages = rows["neural"]
        for i, case in enumerate(pages):
            if case["status"] != "ok":
                continue
            j = next(
                (
                    k
                    for step in range(1, len(panel))
                    if pages[k := (i + step) % len(panel)]["status"] == "ok"
                    and panel[k]["article_url"] != panel[i]["article_url"]
                ),
                None,
            )
            require(j is not None, "No eligible exchanged article")
            source, palette = read_page(archives["neural"], case["source"])
            donor, other = read_page(archives["neural"], pages[j]["source"])
            exchanged = source.with_context(donor)
            merged = other | palette
            swap_blob = png(
                pack({f: [merged[w] for w in getattr(exchanged, f)] for f in ORDER})
            )
            swap_name = f"{i:03d}/source.png"
            exchanges.writestr(swap_name, swap_blob)
            with Image.open(BytesIO(swap_blob)) as im:
                swapped, swap_palette = unpack(im)
            require(swapped == exchanged, "Exchanged page lost words")
            for name, archive in archives.items():
                entry = rows[name][i]
                entry.update(
                    donor_id=pages[j]["id"],
                    exchanged_source=swap_name,
                    exchanged_source_sha256=sha256(swap_blob).hexdigest(),
                    arms={},
                )
                literals = old_literals if name == "old" else {}
                for arm, page, ink in (
                    ("trained", source, palette),
                    ("identity", source, palette),
                    ("exchanged", swapped, swap_palette),
                ):
                    if arm == "identity":
                        answer = page.sentence
                    else:
                        if name == "neural":
                            answer, candidates = net.write(net.prepare(page, ink))
                        else:
                            answer, candidates = old.write(page)
                        prefix = "exchanged_" if arm == "exchanged" else ""
                        entry[prefix + "candidates"], entry[prefix + "reachable"] = (
                            shortlist(answer, candidates, page.sentence)
                        )
                    blob = png(answer_image(answer, ink, literals))
                    member = f"{i:03d}/{arm}.png"
                    archive.writestr(member, blob)
                    entry["arms"][arm] = dict(
                        image=member, sequence=answer, sha256=sha256(blob).hexdigest()
                    )
    return rows


def replay(stage, rows, weights):
    first = next(r for r in rows if r["status"] == "ok")
    with TemporaryDirectory(dir=stage) as tmp, ZipFile(
        stage / "neural/pixels.zip"
    ) as z:
        source, answer = Path(tmp) / "page.png", Path(tmp) / "answer.png"
        source.write_bytes(z.read(first["source"]))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_context_span_writer",
                "--model",
                str(weights),
                "--page",
                str(source),
                "--output",
                str(answer),
            ],
            check=True,
            cwd=ROOT,
        )
        require(
            answer.read_bytes() == z.read(first["arms"]["trained"]["image"]),
            "Restored CLI PNG mismatch",
        )
    return dict(
        id=first["id"],
        source=first["source"],
        source_sha256=first["source_sha256"],
        output=first["arms"]["trained"]["image"],
        output_sha256=first["arms"]["trained"]["sha256"],
        weights_sha256=file_hash(weights),
        byte_exact=True,
    )


def publish_ready(work):
    ready = work / ".ready"
    if ready.exists():
        for name in (*NAMES, "exchanged_inputs.zip", "replay.json", "freeze.json"):
            if (ready / name).exists():
                require(
                    not (work / name).exists(), f"Conflicting frozen artifact: {name}"
                )
                (ready / name).rename(work / name)
        ready.rmdir()
    result = json.loads((work / "freeze.json").read_bytes())
    for name, expected in result["files"].items():
        require(file_hash(work / name) == expected, f"Changed sealed file {name}")
    return result


def run():
    require(
        len(os.sched_getaffinity(0)) == 1, "Run with one CPU in the registered cgroup"
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = bindings()
        fit = ensure_fit(pins)
        if not ((WORK / "freeze.json").exists() or (WORK / ".ready").exists()):
            started = monotonic()
            panel = list(islice(data.inputs("dev"), START, START + COUNT))
            require(
                len(panel) == len({r["id"] for r in panel}) == COUNT,
                "Incomplete or repeated source roster",
            )
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp) / "packet"
                stage.mkdir()
                rows = generate(
                    panel, stage, restore(MODEL), *joblib.load(DEFAULT_MODEL)
                )
                replay_receipt = replay(stage, rows["neural"], MODEL)
                save(stage / "replay.json", replay_receipt)
                elapsed = monotonic() - started
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                require(
                    fit["seconds"] + elapsed <= 2700 and rss < 6 * 1024**2,
                    "Exceeded resource budget",
                )
                exchange_sha = file_hash(stage / "exchanged_inputs.zip")
                for name in NAMES:
                    save(
                        stage / name / "emissions.json",
                        dict(
                            **pins,
                            cases=rows[name],
                            writer=name,
                            weights_sha256=fit["weights_sha256"]
                            if name == "neural"
                            else OLD_SHA,
                            pixels_sha256=file_hash(stage / name / "pixels.zip"),
                            exchanged_inputs_sha256=exchange_sha,
                            development_start=START,
                            development_count=COUNT,
                            generation_seconds=elapsed,
                            peak_rss_kib=rss,
                        ),
                    )
                paths = sorted(p for p in stage.rglob("*") if p.is_file())
                save(
                    stage / "freeze.json",
                    dict(
                        files={str(p.relative_to(stage)): file_hash(p) for p in paths},
                        protocol_sha256=pins["protocol_sha256"],
                        weights_sha256=fit["weights_sha256"],
                    ),
                )
                stage.rename(WORK / ".ready")
        receipt = publish_ready(WORK)
        require(
            receipt["weights_sha256"] == fit["weights_sha256"],
            "Freeze differs from final state",
        )
        for name in NAMES:
            print(name, receipt["files"][name + "/emissions.json"], flush=True)


if __name__ == "__main__":
    run()
