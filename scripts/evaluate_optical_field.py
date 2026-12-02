"""Score locked weights on new book prompts and preserve physical inputs and output pixels."""

import json
import re
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from scipy.special import logsumexp
import torch

from ilm.visual_lm.optical_field import FieldWriter, text_ids
from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text
from scripts.evaluate_passage_selector import write_array
from scripts.prepare_optical_field import EVID, WORK, MODEL, ROOT, LIMIT, put, sha
from scripts.score_passage_selector import bounds
from scripts.train_span_choice import gpu_owner
from scripts.verse_gpu_runtime import configure_cuda_cli

ARCHIVE = ROOT / "publication/ilm-nature/evidence/optical_field_outputs.zip"
NLL_WIDTH = 32
WORD = re.compile("[A-Za-z]+")


def bits(writer, inputs, targets):
    history = inputs.copy()
    per = []
    for y in targets[:, :NLL_WIDTH].T:
        scores = writer.logits(history)
        per.append(
            (logsumexp(scores, axis=1) - scores[np.arange(len(y)), y]) / np.log(2)
        )
        history[:, :-1] = history[:, 1:]
        history[:, -1] = y
    return np.stack(per, axis=1)


def words(s, terminated, require_initial=True):
    matches = list(WORD.finditer(s))
    if require_initial and matches and matches[0].start() != 0:
        return []
    if matches and matches[-1].end() == len(s) and not terminated:
        matches.pop()
    return [m.group() for m in matches]


def measure(rows, predicted, lengths, loss):
    flags = {
        k: []
        for k in (
            "one",
            "two",
            "three",
            "absent",
            "repeat",
            "stop",
            "true_stop",
            "stop_right",
            "early_stop",
            "missed_stop",
            "first_cell",
        )
    }
    eligible = {k: [] for k in ("one", "two", "three", "absent")}
    for row, emit, n in zip(rows, predicted, lengths, strict=True):
        ref = row["reference"]
        before, end, _ = ref.partition("\n")
        gold = words(before, bool(end))
        got = words(emit, n < LIMIT)
        absent = bool(gold) and gold[0] not in WORD.findall(row["prefix"])
        for k, num in (("one", 1), ("two", 2), ("three", 3), ("absent", 1)):
            eligible[k].append(len(gold) >= num and (k != "absent" or absent))
            flags[k].append(len(gold) >= num and gold[:num] == got[:num])
        complete = words(emit, n < LIMIT, require_initial=False)
        trigrams = list(zip(complete, complete[1:], complete[2:]))
        flags["repeat"].append(len(set(trigrams)) < len(trigrams))
        flags["stop"].append(n < LIMIT)
        flags["true_stop"].append(bool(end))
        flags["stop_right"].append(bool(end) and n == len(before))
        flags["early_stop"].append(n < LIMIT and n < len(before))
        flags["missed_stop"].append(bool(end) and n > len(before))
        flags["first_cell"].append(emit[:1] == ref[:1])
    flags = {k: np.asarray(v, bool) for k, v in flags.items()}
    eligible = {k: np.asarray(v, bool) for k, v in eligible.items()}
    flags["bits"] = loss.mean(1)
    return flags, eligible


def main():
    configure_cuda_cli()
    torch.set_num_threads(2)
    receipt = json.loads((EVID / "fit.json").read_text())
    for k, v in receipt["files"].items():
        assert sha((MODEL / k).read_bytes()) == v["sha256"]
    raw = (WORK / "test.json").read_bytes()
    assert (
        sha(raw) == json.loads((EVID / "books.json").read_text())["files"]["test.json"]
    )
    rows = json.loads(raw)
    if ARCHIVE.exists() or (EVID / "results.json").exists():
        raise RuntimeError("Completed output archive or receipt already exists")
    temp = WORK / "generation.tmp.zip"
    arms = {}
    totals = {}
    examples = {}
    books = np.array([r["book"] for r in rows])
    start = monotonic()
    with gpu_owner(), ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for arm in ("counts", "all_counts", "short", "long", "exchanged"):
            writer = FieldWriter("long" if arm == "exchanged" else arm, "cuda")
            alpha = writer.alphabet
            lut = alpha.text_table()
            decode = {i: c for c, i in lut.items()}
            assert len(decode) == len(lut)
            prefix = np.stack([text_ids(r["prefix"], lut) for r in rows])
            target = np.stack([text_ids(r["reference"], lut) for r in rows])
            display = alpha.cells.copy()
            display[0] = read_text("¶", DEFAULT_FONT)[0]
            if not arms:
                write_array(z, "given/input-pixels", display[prefix])
                write_array(z, "given/published-pixels", display[target])
                write_array(z, "given/book", books)
            if arm == "exchanged":
                order = np.roll(np.arange(len(rows)), 32)
                assert (books != books[order]).all()
                prefix[:, :-5] = prefix[order, :-5]
                write_array(z, "exchanged/donors", order)
            loss = bits(writer, prefix, target)
            output, lengths = writer.generate(prefix, LIMIT)
            text = [
                "".join(decode[k] for k in piece[:n])
                for piece, n in zip(output, lengths, strict=True)
            ]
            pix = [
                alpha.cells[piece[:n]] for piece, n in zip(output, lengths, strict=True)
            ]
            write_array(z, arm + "/pixels", np.concatenate(pix))
            write_array(z, arm + "/offsets", np.cumsum(np.r_[0, lengths]))
            write_array(z, arm + "/bits", loss)
            flags, eligible = measure(rows, text, lengths, loss)
            arms[arm] = flags
            totals[arm] = {
                k: int((v & eligible[k]).sum()) if k in eligible else int(v.sum())
                for k, v in flags.items()
                if k != "bits"
            }
            totals[arm]["bits"] = float(loss.mean(dtype=np.float64))
            examples[arm] = [text[i] for i in (0, 32, 64)]
            print(arm, totals[arm], flush=True)
    intervals = {}
    for other in ("counts", "all_counts", "short", "exchanged"):
        intervals[other] = {}
        for k in ("one", "two", "three", "absent", "bits"):
            mask = eligible.get(k, np.ones(len(rows), bool))
            intervals[other][k] = bounds(
                arms["long"][k][mask], arms[other][k][mask], books[mask]
            )
    result = {
        "arms": totals,
        "examples": examples,
        "examples_at": [0, 32, 64],
        "seconds": monotonic() - start,
        "primary_pass": bool(
            intervals["short"]["bits"][1] < 0
            and intervals["short"]["two"][0] > 0
            and totals["long"]["two"] > totals["all_counts"]["two"]
        ),
        "long_minus": intervals,
        "eligible": {k: int(v.sum()) for k, v in eligible.items()},
        "passages": len(rows),
        "books": len(set(books)),
    }
    temp.replace(ARCHIVE)
    result["pixels_sha256"] = sha(ARCHIVE.read_bytes())
    put(EVID / "results.json", result)
    print("primary", result["primary_pass"], flush=True)


if __name__ == "__main__":
    main()
