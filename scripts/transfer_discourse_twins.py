"""Render the two terminal writers' dictionary replies and form an arm-masked review packet."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from ilm.visual_lm.discourse_actions import WordImages
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import read_runs
from scripts.evaluate_discourse_twins import load
from scripts.train_discourse_twins import WORK, ROOT, digest, save_json, single_owner

PAPER = ROOT / "publication/ilm-nature/evidence"
RELEASES = {
    "visual_boundary_origins": "b2ec980a1948d604e2af5fcf9078f5000d3a631bc19a2c93e238c552f9eb5de2",
    "grounded_ink_pages": "d51da23d4d0916c6331c2613da404bdb415917153e8bb8b349e7000d7690d1b7",
}


def inputs():
    records = []
    for name, expected in RELEASES.items():
        release = PAPER / (name + ".zip")
        if digest(release) != expected:
            raise ValueError("Changed dictionary source archive")
        with ZipFile(release) as archive:
            if name == "visual_boundary_origins":
                question = archive.read("question.png")
                roster = [
                    (
                        f"origin/{i:03d}",
                        f"origin/{i:03d}/page.png",
                        f"origin/{i:03d}/reader.png",
                    )
                    for i in range(24)
                ]
            else:
                question = archive.read("inputs/question.png")
                roster = []
                for member in sorted(archive.namelist()):
                    if member == "inputs/question.png" or not member.startswith(
                        "inputs/"
                    ):
                        continue
                    family = member[len("inputs/") : -4]
                    roster.append(
                        (
                            "natural-edits/" + family,
                            member,
                            "outputs/" + family + "/reader.png",
                        )
                    )
            if len(roster) != 24:
                raise ValueError(f"Incorrect panel size for {name}")
            records.extend(
                (case, archive.read(page), question, archive.read(reader))
                for case, page, reader in roster
            )
    return records


def emit(work):
    output = work / "dictionary-transfer"
    output.mkdir(parents=True, exist_ok=True)
    with single_owner(output / "owner.lock"):
        if (output / "emissions.json").exists():
            return
        models = {
            a: (load(work / a, "cpu"), WordImages.from_motors(work / a / "motors.zip"))
            for a in ("ordinary", "paired")
        }
        records = inputs()
        with TemporaryDirectory(dir=output) as temp:
            stage = Path(temp)
            ledger = []
            with (
                ZipFile(stage / "answers.zip", "w") as named,
                ZipFile(stage / "review.zip", "w") as blind,
            ):
                # The central directory and review form reveal no arm order or source-order grouping.
                assignments = [
                    (i, a) for i in range(len(records)) for a in ("reader", *models)
                ]
                secrets.SystemRandom().shuffle(assignments)
                for ordinal, (i, arm) in enumerate(assignments):
                    case, page, question, selected = records[i]
                    if arm == "reader":
                        result, meta = selected, dict(archived_passage=True)
                    else:
                        model, index = models[arm]
                        with Image.open(BytesIO(selected)) as im:
                            ids = [
                                index.read_word(w)
                                for line in read_runs(im)
                                for w in line
                            ]
                        if ids:
                            groups, meta = model.generate(
                                ids, index.features_for(ids), index
                            )
                        else:
                            groups, meta = (
                                [],
                                dict(stopped=False, reason="empty_reader_evidence"),
                            )
                        out = BytesIO()
                        render_answer(
                            [[index.word_ink(w) for w in g] for g in groups]
                        ).save(out, format="PNG")
                        result = out.getvalue()
                    blind_id = f"review-{ordinal:03d}"
                    for leaf, content in (
                        ("source", page),
                        ("question", question),
                        ("answer", result),
                    ):
                        blind.writestr(f"{blind_id}/{leaf}.png", content)
                    named.writestr(f"{case}/{arm}.png", result)
                    ledger.append(
                        dict(
                            case=case,
                            arm=arm,
                            review=blind_id,
                            trace=meta,
                            pixels_file_sha256=sha256(result).hexdigest(),
                        )
                    )
            save_json(
                stage / "emissions.json",
                dict(
                    cases=len(records),
                    sources=RELEASES,
                    weights={a: digest(work / a / "model.safetensors") for a in models},
                    raw=digest(stage / "answers.zip"),
                    blind=digest(stage / "review.zip"),
                    ledger=ledger,
                ),
            )
            for name in ("answers.zip", "review.zip", "emissions.json"):
                (stage / name).replace(output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        print("Frozen dictionary sources and reader outputs:", len(inputs()))
    else:
        import torch

        torch.set_num_threads(1)
        emit(args.work)
