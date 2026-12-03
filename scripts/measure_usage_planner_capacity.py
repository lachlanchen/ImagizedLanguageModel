"""Measure exact definition coverage of a frozen word-and-frame inventory."""

import argparse
from collections import Counter
import gzip
import json
from zipfile import ZipFile

from ilm.visual_lm.usage_planner import Planner, read_png
from scripts import assess_visual_usage as assessment
from scripts.etym import prepare_kaikki_chinese_senses as corpus


ROOT = corpus.ROOT
GENERATED = ROOT / "references/evidence/visual_usage_planner"
ASSESSED = ROOT / "references/evidence/visual_usage_planner_assessment"
OUT = ROOT / "references/evidence/usage_planner_capacity"
CHECKPOINT = ROOT / "models/visual_usage_planner/planner.joblib"


def constructions(target, words, frames):
    """Enumerate all and only the (word, frame) pairs spelling the target tiles."""
    for start in range(len(target)):
        for end in range(start + 1, len(target) + 1):
            word = target[start:end]
            if word in words:
                frame = target[:start], target[end:]
                if frame in frames:
                    yield words[word], frames[frame], start, end


def checked(path, digest):
    if assessment.hashfile(path) != digest:
        raise ValueError(f"Digest mismatch for {path}")


def measure(model, emissions, ledger, images):
    words = {w: i for i, w in enumerate(model.anchors)}
    frames = {f: i for i, f in enumerate(model.frames)}
    counts = Counter()
    records = []
    for original, scored, source in zip(
        emissions, ledger, corpus.dev_sources(), strict=True
    ):
        if original["id"] != scored["id"] or source["id"] != original["id"]:
            raise ValueError("Headword order differs from the independent join")
        reach = []
        for q, g, s in zip(
            original["examples"], scored["examples"], source["examples"], strict=True
        ):
            if not q["id"] == g["id"] == s["id"]:
                raise ValueError("Example order differs from the independent join")
            trace = q["arms"]["planned"]
            gold = source["candidates"][g["target"]]["keys"]
            choices = list(constructions(gold, words, frames))
            word = tuple(trace["anchor"])
            anchor = words[word]
            frame = trace["frame_id"]
            prefix, suffix = model.frames[frame]
            output = read_png(images.read(trace["png"] + ".png"))
            if (
                trace["png"] != g["arms"]["planned"]["png"]
                or output != prefix + word + suffix
            ):
                raise ValueError("Released output differs from its construction")
            for w, f, start, end in choices:
                p, t = model.frames[f]
                if p + model.anchors[w] + t != gold or (len(p), len(gold) - len(t)) != (
                    start,
                    end,
                ):
                    raise ValueError("Target construction did not replay")
            exact = output == gold
            if exact != g["arms"]["planned"]["exact"]:
                raise ValueError("Exactness differs from independent assessment")
            if exact:
                if not any(w == anchor and f == frame for w, f, _, _ in choices):
                    raise ValueError("Missing the exact released construction")
                outcome = "exact"
            elif any(w == anchor for w, _, _, _ in choices):
                outcome = "selected_frame_missed"
            elif choices:
                outcome = "selected_word_missed"
            else:
                outcome = "inexpressible"
            counts[outcome] += 1
            in_train = gold in model.glosses
            counts["whole_training_gloss"] += in_train
            counts["expressible_new_gloss"] += bool(choices) and not in_train
            counts["inexpressible_training_gloss"] += not choices and in_train
            reach.append(bool(choices))
            records.append(
                dict(
                    head=source["id"],
                    example=q["id"],
                    outcome=outcome,
                    target_index=g["target"],
                    whole_training_gloss=in_train,
                    selected=[anchor, frame],
                    witnesses=choices,
                )
            )
        if len(reach) != 2:
            raise ValueError("Expected two queries per headword")
        counts["both_expressible"] += all(reach)
    if len(records) != 408 or len({r["example"] for r in records}) != 408:
        raise ValueError("Incomplete cohort")
    return dict(counts), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--exact-sha256", required=True)
    args = parser.parse_args()
    checked(GENERATED / "freeze.json", args.freeze_sha256)
    checked(ASSESSED / "exact.json", args.exact_sha256)
    frozen = assessment.read(GENERATED / "freeze.json")
    exact = assessment.read(ASSESSED / "exact.json")
    if exact["freeze"] != args.freeze_sha256:
        raise ValueError("Exact assessment is for another freeze")
    checked(ASSESSED / "exact.jsonl.gz", exact["ledger_sha256"])
    for name, digest in frozen["files"].items():
        checked(GENERATED / name, digest)
    for name, digest in frozen["bindings"].items():
        checked(ROOT / name, digest)
    model = Planner.load(CHECKPOINT)
    rows = assessment.read(GENERATED / "emissions.json")["cases"]
    with ZipFile(GENERATED / "pixels.zip") as archive, gzip.open(
        ASSESSED / "exact.jsonl.gz", "rt"
    ) as f:
        counts, records = measure(model, rows, map(json.loads, f), archive)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "constructions.jsonl.gz"
    lines = ((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in records)
    assessment.save(path, gzip.compress(b"".join(lines), mtime=0))
    result = dict(
        freeze=args.freeze_sha256,
        exact_receipt=args.exact_sha256,
        checkpoint=assessment.hashfile(CHECKPOINT),
        heads=len(rows),
        usages=len(records),
        constructions_sha256=assessment.hashfile(path),
        counts=counts,
    )
    assessment.save(OUT / "result.json", assessment.encode(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
