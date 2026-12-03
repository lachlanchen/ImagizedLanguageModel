"""Fit the registered commentary reader, then freeze all source-only challenge outputs."""

from collections import Counter
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from safetensors.torch import save_model
import torch

from ilm.visual_lm import duan_page, duan_reader
from ilm.visual_lm.duan_reader import DuanReader, NoteExample, encode
from scripts import write_duan_commentary as cli
from scripts.etym import prepare_duan_commentary as data

ROOT = cli.ROOT
WORK = ROOT / "artifacts/duan_commentary"
SEED = 20261204
PROTOCOL = ROOT / "references/duan_pictured_commentary_protocol.md"


def digest(path):
    hasher = sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def picture(archive, member, image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    blob = buf.getvalue()
    archive.writestr(member, blob)
    return {"member": member, "sha256": sha256(blob).hexdigest()}


def prepare_train():
    examples, gold = [], []
    entries = 0
    for entry in data.load("train"):
        clauses = tuple(encode(c) for c in entry["clauses"])
        for note in entry["notes"]:
            examples.append(NoteExample.prepare(encode(note["query"]), clauses))
            gold.append(note["target"])
        entries += 1
    if not examples:
        raise ValueError("Training partition is empty")
    return examples, gold, entries


def prepare_fit(pins):
    # Fit and receipt publish as one directory, allowing source-only generation to retry.
    state_dir = WORK / "fit"
    if not state_dir.exists():
        started = monotonic()
        examples, gold, entries = prepare_train()
        prep_seconds = monotonic() - started
        model = DuanReader()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        rng = Random(SEED)
        epochs = []
        fit_started = monotonic()
        for epoch in range(6):
            order = list(range(len(gold)))
            rng.shuffle(order)
            total = 0.0
            for start in range(0, len(order), 64):
                batch = order[start : start + 64]
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(
                    [examples[i] for i in batch], [gold[i] for i in batch]
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            epochs.append({"epoch": epoch + 1, "mean_nll": total / len(gold)})
            print(f"Pass {epoch+1}/6 mean NLL {total / len(gold):.5f}", flush=True)
        elapsed = monotonic() - fit_started
        with TemporaryDirectory(dir=WORK) as tmp:
            stage = Path(tmp) / "fit"
            stage.mkdir()
            weights = stage / "model.safetensors"
            save_model(model, str(weights))
            restored = cli.restore(weights)
            if any(
                not torch.equal(t, restored.state_dict()[k])
                for k, t in model.state_dict().items()
            ):
                raise RuntimeError("Checkpoint restore changed model tensors")
            save(
                stage / "fit.json",
                {
                    **pins,
                    "model_sha256": digest(weights),
                    "seed": SEED,
                    "training_entries": entries,
                    "training_notes": len(gold),
                    "epochs": epochs,
                    "updates": 6 * ((len(gold) + 63) // 64),
                    "prep_seconds": prep_seconds,
                    "fit_seconds": elapsed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                },
            )
            stage.rename(state_dir)
    fit = json.loads((state_dir / "fit.json").read_bytes())
    if (
        any(fit.get(k) != v for k, v in pins.items())
        or digest(state_dir / "model.safetensors") != fit["model_sha256"]
    ):
        raise ValueError("Existing fitted state differs from the registered sources")
    return fit


@torch.inference_mode()
def emit(stage, weights):
    model = cli.restore(weights)
    palette = data.load_palette()
    rows = []
    with ZipFile(stage / "pixels.zip", "w") as archive:
        for split in ("test", "demo"):
            for i, entry in enumerate(data.inputs(split)):
                stem = f"{split}/{i:05d}"
                page = duan_page.pack_page(entry["clauses"], palette)
                page_ref = picture(archive, stem + "/page.png", page)
                clauses, source_ink = duan_page.read_page(page)
                if tuple(map(tuple, clauses)) != tuple(map(tuple, entry["clauses"])):
                    raise ValueError("Rendered page changed one of its clauses")
                reps = tuple(encode(c) for c in clauses)
                replies = {}
                for j, note in enumerate(entry["notes"]):
                    query_image = duan_page.pack_note(note["query"], palette)
                    note_ref = picture(archive, f"{stem}/note-{j:02d}.png", query_image)
                    q, _ = duan_page.read_note(query_image)
                    if tuple(q) != tuple(note["query"]):
                        raise ValueError("Rendered note changed its ink sequence")
                    sample = NoteExample.prepare(encode(q), reps)
                    arms = {}
                    for arm in ("learned", "lexical", "first"):
                        ix = model.choose(sample, arm)
                        if ix not in replies:
                            reply = duan_page.pack_reply(clauses[ix], source_ink)
                            replies[ix] = picture(
                                archive, f"{stem}/reply-{ix:02d}.png", reply
                            )
                        arms[arm] = {"index": ix, "png": replies[ix]}
                    rows.append(
                        {
                            "id": note["id"],
                            "split": split,
                            "headword": entry["char"],
                            "entry_id": entry["id"],
                            "page_png": page_ref,
                            "note_png": note_ref,
                            "arms": arms,
                        }
                    )
    if not any(r["split"] == "test" for r in rows) or len(
        {(r["split"], r["id"]) for r in rows}
    ) != len(rows):
        raise ValueError("Missing or repeated challenge IDs")
    save(stage / "emissions.json", {"cases": rows})
    return dict(Counter(r["split"] for r in rows))


@contextmanager
def owner():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use a single CPU in the registered resource envelope")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    pins = {
        "protocol_sha256": digest(PROTOCOL),
        "preparation_sha256": digest(data.RECEIPT),
        "model_code_sha256": digest(duan_reader.__file__),
        "page_code_sha256": digest(duan_page.__file__),
        "prepared_source_code_sha256": digest(data.__file__),
        "cli_sha256": digest(cli.__file__),
        "runner_sha256": digest(__file__),
    }
    with owner():
        fit = prepare_fit(pins)
        weights = WORK / "fit/model.safetensors"
        if not (WORK / "freeze.json").exists():
            started = monotonic()
            with TemporaryDirectory(dir=WORK) as tmp:
                stage = Path(tmp)
                counts = emit(stage, weights)
                elapsed = monotonic() - started
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if (
                    fit["fit_seconds"] + fit["prep_seconds"] + elapsed > 2700
                    or rss >= 6 * 1024**2
                ):
                    raise RuntimeError("Measured workload exceeds its registered limit")
                save(
                    stage / "freeze.json",
                    {
                        **pins,
                        "model_sha256": fit["model_sha256"],
                        "emissions_sha256": digest(stage / "emissions.json"),
                        "pixels_sha256": digest(stage / "pixels.zip"),
                        "fit_sha256": digest(WORK / "fit/fit.json"),
                        "notes": counts,
                        "generation_seconds": elapsed,
                        "peak_rss_kib": rss,
                    },
                )
                for name in ("pixels.zip", "emissions.json", "freeze.json"):
                    (stage / name).replace(WORK / name)
        seal = json.loads((WORK / "freeze.json").read_bytes())
        for name in ("emissions.json", "pixels.zip"):
            if digest(WORK / name) != seal[name.split(".")[0] + "_sha256"]:
                raise ValueError("Output archive differs from seal")
        if (
            any(seal.get(k) != v for k, v in pins.items())
            or digest(weights) != seal["model_sha256"]
        ):
            raise ValueError("Changed source or checkpoint")
        cli.MODEL.parent.mkdir(parents=True, exist_ok=True)
        if cli.MODEL.exists() and digest(cli.MODEL) != seal["model_sha256"]:
            raise FileExistsError(
                "Refusing to overwrite a different published checkpoint"
            )
        if not cli.MODEL.exists():
            with TemporaryDirectory(dir=cli.MODEL.parent) as tmp:
                export = Path(tmp) / "model.safetensors"
                export.write_bytes(weights.read_bytes())
                export.replace(cli.MODEL)
        print(f"Joint freeze SHA-256 {digest(WORK/'freeze.json')}", flush=True)


if __name__ == "__main__":
    main()
