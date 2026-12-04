"""Recount exclusive glossary-word coverage directly from original PNGs and frozen logits."""

import argparse
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
OUT = EVIDENCE / "visual_cue_shortlist"
PREDICTIONS = EVIDENCE / "visual_cue_writer"
OPTIONS = EVIDENCE / "visual_usage_writer"
ATTACHMENTS = EVIDENCE / "visual_cue_assessment/exact.jsonl.gz"
PREDICTIONS_SHA = "a8ecde646c81e37d418b24d7214d06a307b112271809e74ec9b4368df2225eb5"
OPTIONS_SHA = "e25703cde260c864e5fd7e162758f3d99967d3bc755ea7ae65dc1849ac5ba7b7"
ATTACHMENTS_SHA = "9848a8559dd9bd9261c433a51be32fbb54a240621e5bdcad3306b354921e9a20"
ARMS = {"true_cue": "genuine", "swapped_cue": "exchanged"}
KS = (1, 8, 64, 4500)
SHAPE = (204, 2, 4500)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    require(actual == expected, f"Digest mismatch for {path}")
    return actual


def read(path):
    return json.loads(path.read_bytes())


def read_gzip_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def word_runs(png, digest, alphabet):
    require(hashlib.sha256(png).hexdigest() == digest, "PNG address mismatch")
    with Image.open(io.BytesIO(png)) as image:
        require(image.format == "PNG" and image.mode == "L" and image.height == 32
                and image.width >= 32 and image.width % 32 == 0, "Invalid definition strip")
        ink = ImageOps.invert(image)
        keys = [hashlib.sha256(ink.crop((x, 0, x + 32, 32)).tobytes()).hexdigest()
                for x in range(0, ink.width, 32)]
    return {tuple(run) for is_alpha, run in groupby(keys, alphabet.__contains__) if is_alpha}


def log_sum(values):
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(float(x) - peak) for x in values))


def rank_mass(logits, indices):
    """First eligible rank by outranker count, and explicit temperature-0.5 log mass."""
    scores = logits.astype(np.float64) * 2
    best = max(indices, key=lambda i: (scores[i], -i))
    rank = 1 + np.count_nonzero(scores > scores[best]) + np.count_nonzero(scores[:best] == scores[best])
    return int(rank), log_sum(scores[indices]) - log_sum(scores)


def summarize(rows):
    items = [item for pair in rows for item in pair]
    sizes = Counter(len(item["indices"]) for item in items)
    paired = [pair for pair in rows if all(item["indices"] for item in pair)]
    differences = [
        math.fsum(item["own_log_mass"] - item["mate_log_mass"] for item in pair) / 2
        for pair in paired
    ]
    require(differences, "No mutually eligible headwords")
    values = np.array(differences)
    rng = np.random.Generator(np.random.PCG64(20261204))
    resamples = rng.integers(len(values), size=(10000, len(values)))
    lo, hi = np.percentile(np.mean(values[resamples], axis=1), [2.5, 97.5])
    by_k = {}
    for k in KS:
        by_k[str(k)] = {}
        for side in ("own", "mate"):
            flags = [[item.get(side + "_rank", SHAPE[-1] + 1) <= k for item in pair] for pair in rows]
            by_k[str(k)][side] = {"queries": sum(map(sum, flags)), "both": sum(map(all, flags))}
    return {
        "inventory_queries": len(items) - sizes[0], "inventory_pairs": len(paired),
        "eligible_set_size_histogram": dict(sorted(sizes.items())), "by_k": by_k,
        "paired_log_mass": {"mean": math.fsum(differences) / len(values), "ci95": [lo, hi],
                            "positive": sum(x > 1e-12 for x in differences),
                            "negative": sum(x < -1e-12 for x in differences),
                            "tied": sum(abs(x) <= 1e-12 for x in differences)},
    }


def authenticate(freeze_sha, logits_sha):
    check_file(OUT / "freeze.json", freeze_sha)
    freeze = read(OUT / "freeze.json")
    require(freeze["logits_sha256"] == logits_sha and freeze["source"] == PREDICTIONS_SHA
            and freeze["shape"] == list(SHAPE), "Release binding mismatch")
    check_file(OUT / "logits.npz", logits_sha)
    check_file(ROOT / "scripts/measure_visual_cue_shortlist.py", freeze["code_sha256"])
    check_file(PREDICTIONS / "freeze.json", PREDICTIONS_SHA)
    pred = read(PREDICTIONS / "freeze.json")
    check_file(PREDICTIONS / "emissions.json", pred["files"]["emissions.json"])
    cases = read(PREDICTIONS / "emissions.json")["cases"]
    head_ids = [c["id"] for c in cases]
    example_ids = [[q["id"] for q in c["examples"]] for c in cases]
    require(len(cases) == len(set(head_ids)) == SHAPE[0] and head_ids == freeze["heads"]
            and example_ids == freeze["examples"] and all(len(ids) == 2 for ids in example_ids)
            and len({q for pair in example_ids for q in pair}) == 408, "Source order/count mismatch")
    inventories, arrays = {}, {}
    with np.load(OUT / "logits.npz", allow_pickle=False) as archive:
        require(set(archive.files) == set(ARMS), "Unexpected logits members")
        for arm, model in ARMS.items():
            inventory = f"models/visual_cue_writer/{model}/cue_words.json"
            check_file(ROOT / inventory, pred["bindings"][inventory])
            words = read(ROOT / inventory)
            indices = {tuple(word): i for i, word in enumerate(words)}
            require(len(words) == len(indices) == SHAPE[-1], "Cue inventory mismatch")
            logits = archive[arm]
            require(logits.shape == SHAPE and logits.dtype == np.float32 and np.isfinite(logits).all(),
                    "Invalid cue score tensor")
            for rows, case in zip(logits, cases, strict=True):
                for vector, item in zip(rows, case["examples"], strict=True):
                    trace = item["cue_traces"][arm]
                    idx = int(vector.argmax())
                    require(idx == trace["cue_index"] and words[idx] == trace["cue_word"]
                            and float(vector[idx]) == trace["cue_logit"], "Top choice trace mismatch")
            inventories[arm], arrays[arm] = indices, logits
    return cases, inventories, arrays, pred["bindings"]


def recount(freeze_sha, logits_sha):
    cases, inventories, arrays, bindings = authenticate(freeze_sha, logits_sha)
    check_file(OPTIONS / "freeze.json", OPTIONS_SHA)
    options_seal = read(OPTIONS / "freeze.json")
    for name in ("emissions.json", "pixels.zip"):
        check_file(OPTIONS / name, options_seal["files"][name])
    alphabet_path = "references/evidence/kaikki_chinese_senses/characters.json"
    check_file(ROOT / alphabet_path, bindings[alphabet_path])
    alphabet = {key for ch, key in read(ROOT / alphabet_path).items() if ch.isalpha()}
    check_file(ATTACHMENTS, ATTACHMENTS_SHA)
    originals = read(OPTIONS / "emissions.json")["cases"]
    joined = read_gzip_rows(ATTACHMENTS)
    records = []
    png_ids = set()
    with ZipFile(OPTIONS / "pixels.zip") as archive:
        for i, (case, orig, join) in enumerate(zip(cases, originals, joined, strict=True)):
            ids = [e["id"] for e in case["examples"]]
            require(case["id"] == orig["id"] == join["id"] and orig["head"] == case["head"]
                    and ids == [e["id"] for e in orig["examples"]] == [e["id"] for e in join["examples"]]
                    and [e["png"] for e in case["examples"]] == [e["png"] for e in orig["examples"]],
                    "Attachment source mismatch")
            targets = [q["target"] for q in join["examples"]]
            require(sorted(targets) == [0, 1] and len(orig["candidates"]) == 2, "Invalid attachment")
            words = []
            for target in targets:
                png_id = orig["candidates"][target]["png"]
                words.append(word_runs(archive.read(png_id + ".png"), png_id, alphabet))
                png_ids.add(png_id)
            record = {"id": case["id"], "examples": ids, "arms": {}}
            for arm, inventory in inventories.items():
                pair = []
                for j in range(2):
                    ids_in_gloss = sorted(inventory[w] for w in words[j] - words[1 - j] if w in inventory)
                    item = {"indices": ids_in_gloss}
                    if ids_in_gloss:
                        for pos, side in ((j, "own"), (1 - j, "mate")):
                            item[side + "_rank"], item[side + "_log_mass"] = rank_mass(
                                arrays[arm][i, pos], ids_in_gloss)
                    pair.append(item)
                record["arms"][arm] = pair
            records.append(record)
    arms = {arm: summarize([r["arms"][arm] for r in records]) for arm in ARMS}
    true = arms["true_cue"]
    return records, {
        "shortlist_freeze_sha256": freeze_sha, "logits_sha256": logits_sha,
        "cue_freeze_sha256": PREDICTIONS_SHA, "definition_freeze_sha256": OPTIONS_SHA,
        "attachment_ledger_sha256": ATTACHMENTS_SHA, "alphabet_sha256": bindings[alphabet_path],
        "heads": len(records), "usages": len(records) * 2, "top_traces_checked": 816,
        "attached_png_instances_checked": 408, "distinct_attached_pngs": len(png_ids), "arms": arms,
        "branch_gate": true["by_k"]["8"]["own"]["queries"] >= 102 and bool(true["paired_log_mass"]["ci95"][0] > 0),
    }


def compare(records, receipt, primary_sha):
    check_file(OUT / "result.json", primary_sha)
    primary = read(OUT / "result.json")
    require(primary["freeze"] == receipt["shortlist_freeze_sha256"] and primary["reference_join"] == ATTACHMENTS_SHA
            and (primary["heads"], primary["queries"]) == (len(records), 2 * len(records)), "Primary cohort mismatch")
    check_file(OUT / "rows.jsonl.gz", primary["ledger_sha256"])
    largest = 0.0
    for exp, actual in zip(records, read_gzip_rows(OUT / "rows.jsonl.gz"), strict=True):
        require(exp["id"] == actual["id"] and exp["examples"] == actual["examples"]
                and set(actual["arms"]) == set(ARMS), "Primary ledger order mismatch")
        for arm in ARMS:
            for local, theirs in zip(exp["arms"][arm], actual["arms"][arm], strict=True):
                require(local.keys() == theirs.keys(), "Primary ledger schema mismatch")
                for key, value in local.items():
                    if key.endswith("_mass"):
                        largest = max(largest, abs(value - theirs[key]))
                        require(math.isclose(value, theirs[key], abs_tol=1e-12, rel_tol=0), "Log mass differs")
                    else:
                        require(value == theirs[key], f"Primary ledger mismatch at {exp['id']}/{arm}/{key}")
    for arm in ARMS:
        theirs, local = primary["arms"][arm], receipt["arms"][arm]
        for key in ("inventory_queries", "inventory_pairs"):
            require(theirs[key] == local[key], "Inventory coverage differs")
        for k in ("1", "8", "64"):
            require(theirs["by_k"][k] == local["by_k"][k], "Top-k coverage differs")
        for key in ("mean", "ci95", "positive", "negative", "tied"):
            np.testing.assert_allclose(theirs["paired_log_mass"][key], local["paired_log_mass"][key], rtol=0, atol=1e-12)
    require(receipt["branch_gate"] == primary["branch_gate"], "Branch decision differs")
    receipt["primary_comparison"] = {"result_sha256": primary_sha, "ledger_sha256": primary["ledger_sha256"],
                                     "max_absolute_log_mass_difference": largest, "all_rows_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "logits", "primary"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, default=OUT / "independent_recount.json")
    args = parser.parse_args()
    records, receipt = recount(args.freeze_sha256, args.logits_sha256)
    compare(records, receipt, args.primary_sha256)
    receipt["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.write_text(json.dumps(receipt, allow_nan=False, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
