"""Evaluate the terminal DiscoFuse writer and preserve each directly generated image."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from ilm.visual_lm.discofuse_writer import DiscourseWriter
from ilm.visual_lm.discourse_actions import WordImages, batch_for
from ilm.visual_lm.grounded_ink import render_answer
from ilm.visual_lm.natural_reason import picture, read_runs
from scripts.train_discourse_twins import DATA, WORK, atomic, digest, save_json


def load(run, device):
    receipt = json.loads((run / "complete.json").read_text())
    if receipt["families"] != 1_000_000:
        raise ValueError("A full training pass is required for the terminal comparison")
    for filename, key in (
        ("model.safetensors", "weights_sha256"),
        ("motors.zip", "motors_sha256"),
    ):
        if digest(run / filename) != receipt[key]:
            raise ValueError("Terminal export does not match the completed fit")
    model = DiscourseWriter(bank_size=3428).to(device)
    model.load_state_dict(load_file(run / "model.safetensors"))
    return model.eval()


def archived(archive, path, image):
    with archive.open(path, "w") as stream:
        image.save(stream, format="PNG", compress_level=3)


def which_groups(groups, word):
    return [i for i, g in enumerate(groups) if word in g]


def binding(row, groups, side):
    if len(groups) != 2 or not all(groups):
        return False
    if row["kind"] == "exchange":
        words = row["witnesses"][::-1] if side else row["witnesses"]
        return all(which_groups(groups, w) == [k] for k, w in enumerate(words))
    phrase = row.get("hedge_target", row["hedge"])

    def locations(sentence):
        return sum(
            sentence[i : i + len(phrase)] == phrase for i in range(len(sentence))
        )

    counts = [locations(g) for g in groups]
    return counts == (
        [0, 0] if side else [int(i == row["hedge_group"]) for i in range(2)]
    )


@torch.inference_mode()
def evaluate(data, run, destination, device):
    model = load(run, device)
    index = WordImages(data)
    samples = [
        json.loads(row) for row in (data / "dev.jsonl").read_bytes().splitlines()
    ]
    if len(samples) != 1024 or len({r["id"] for r in samples}) != 1024:
        raise ValueError("Unexpected development roster")
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "result.json").exists():
        raise FileExistsError(destination)
    detail = []
    counts = defaultdict(Counter)
    copy_control = Counter()

    def write_images(path):
        with ZipFile(path, "w") as archive:
            for i, row in enumerate(samples):
                pages = [row["src"], row["twin_src"]]
                answers = [row["groups"], row["twin_groups"]]
                batch = batch_for(
                    index, [(p, a) for p in pages for a in answers], device=device
                )
                logs = model.sequence_logp(batch).double().tolist()
                bits = float(
                    (
                        np.logaddexp(0, logs[1] - logs[0])
                        + np.logaddexp(0, logs[2] - logs[3])
                    )
                    / (2 * math.log(2))
                )
                both = logs[0] > logs[1] and logs[3] > logs[2]
                scores = []
                control_pair = []
                for side, page in enumerate(pages):
                    groups, trace = model.generate(
                        page, index.features_for(page), index, max_steps=100
                    )
                    exact = groups == answers[side] and trace["stopped"]
                    bound = binding(row, groups, side) and trace["stopped"]
                    structured = len(groups) == 2 and all(groups) and trace["stopped"]
                    stem = f"{i:04d}/{side}"

                    def ink(groups):
                        return [[index.word_ink(w) for w in g] for g in groups]

                    archived(archive, stem + "-source.png", picture(ink([page])[0]))
                    archived(
                        archive, stem + "-target.png", render_answer(ink(answers[side]))
                    )
                    archived(archive, stem + "-answer.png", render_answer(ink(groups)))

                    def punctuation(gs):
                        return [
                            [
                                g
                                for w in sentence
                                for g in index.words[w]
                                if g in index.edits.marks
                            ]
                            for sentence in gs
                        ]

                    # The literal reader emits one continuous group of the supplied ink.
                    copied = [page]
                    copy_image = render_answer(ink(copied))
                    if sum(read_runs(copy_image), []) != ink(copied)[0]:
                        raise ValueError("Literal control changed a source glyph")
                    archived(archive, stem + "-copy-control.png", copy_image)
                    control_pair.append(binding(row, copied, side))
                    copy_control["two_clause_answers"] += int(
                        len(copied) == 2 and all(copied)
                    )
                    copy_control["exact_answers"] += int(copied == answers[side])
                    punct_match = punctuation(groups) == punctuation(answers[side])
                    scores.append(
                        dict(
                            exact=bool(exact),
                            bound=bool(bound),
                            punctuation_exact=punct_match,
                            stopped=trace["stopped"],
                            two_groups_and_stop=bool(structured),
                            steps=trace["steps"],
                        )
                    )
                copy_control["families"] += 1
                copy_control["both_bound"] += int(all(control_pair))
                entry = dict(
                    id=row["id"],
                    kind=row["kind"],
                    sequence_logp=logs,
                    bits=bits,
                    both_prefer=both,
                    free=scores,
                )
                detail.append(entry)
                for key in ("all", row["kind"]):
                    c = counts[key]
                    c.update(
                        families=1,
                        bits=bits,
                        both_prefer=int(both),
                        both_bound=int(all(r["bound"] for r in scores)),
                        both_exact=int(all(r["exact"] for r in scores)),
                        structured=sum(r["two_groups_and_stop"] for r in scores),
                        stopped=sum(r["stopped"] for r in scores),
                        punctuation_failures=sum(
                            not r["punctuation_exact"] for r in scores
                        ),
                    )

    output = destination / "raw.zip"
    atomic(output, write_images)
    summary = {}
    for key, measures in counts.items():
        rec = dict(measures)
        rec["mean_binding_bits"] = rec.pop("bits") / rec["families"]
        summary[key] = rec
    save_json(
        destination / "result.json",
        dict(
            arm=run.name,
            weights=digest(run / "model.safetensors"),
            raw=digest(output),
            dev_digest=digest(data / "dev.jsonl"),
            measures=summary,
            cases=detail,
            whole_source_copy_control=dict(copy_control),
        ),
    )


@torch.inference_mode()
def write(run, source, output, device):
    """Inference requires the learned weights, motor bank and a pictured source."""
    model = load(run, device)
    index = WordImages.from_motors(run / "motors.zip")
    with Image.open(source) as image:
        words = [index.read_word(w) for row in read_runs(image) for w in row]
    if not words:
        raise ValueError("The pictured source has no word runs")
    groups, trace = model.generate(
        words, index.features_for(words), index, max_steps=100
    )
    render_answer([[index.word_ink(w) for w in row] for row in groups]).save(output)
    print(
        json.dumps(
            dict(stopped=trace["stopped"], steps=trace["steps"], sentences=len(groups))
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["score", "write"])
    parser.add_argument("--arm", choices=["paired", "ordinary"], required=True)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--page", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    run = opts.work / opts.arm
    if opts.action == "score":
        evaluate(opts.data, run, run / "evaluation", opts.device)
    else:
        if opts.page is None or opts.output is None:
            parser.error("write requires --page and --output")
        write(run, opts.page, opts.output, opts.device)
