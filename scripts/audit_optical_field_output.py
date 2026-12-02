"""Distinguish decoder repetition from premise-sensitive prediction on locked weights."""

import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from scipy.special import logsumexp
import torch

from ilm.visual_lm.optical_field import FieldWriter, field_features, text_ids, ORDER
from scripts.evaluate_optical_field import ARCHIVE, LIMIT, WORD, measure
from scripts.evaluate_passage_selector import write_array
from scripts.evaluate_visual_causal_choice import questions, LOWER
from scripts.prepare_optical_field import EVID, WORK, ROOT, normalized, put, sha
from scripts.train_span_choice import gpu_owner
from scripts.verse_gpu_runtime import configure_cuda_cli

SAMPLES = ROOT / "publication/ilm-nature/evidence/optical_field_samples.zip"


def complete_runs(text, stop):
    runs = list(WORD.finditer(text))
    if runs and runs[-1].end() == len(text) and not stop:
        runs.pop()
    return [m.group() for m in runs]


def spelling(streams, stops, vocabulary):
    words = [
        w
        for s, stop in zip(streams, stops, strict=True)
        for w in complete_runs(s, stop)
    ]
    return {"seen": sum(w.lower() in vocabulary for w in words), "runs": len(words)}


def sample(writer):
    rows = json.loads((WORK / "test.json").read_text())
    lut = writer.alphabet.text_table()
    inverse = {i: k for k, i in lut.items()}
    vocabulary = {
        w.lower()
        for s in json.loads((WORK / "training.json").read_text())
        for w in WORD.findall(s)
    }
    prefixes = [text_ids(r["prefix"], lut) for r in rows]
    receipt = {}
    reference = [r["reference"].partition("\n") for r in rows]
    receipt["published_spelling"] = spelling(
        [a for a, _, _ in reference], [bool(b) for _, b, _ in reference], vocabulary
    )
    saved = json.loads((EVID / "results.json").read_text())
    assert saved["pixels_sha256"] == sha(ARCHIVE.read_bytes())
    with ZipFile(SAMPLES, "x", ZIP_DEFLATED) as z:
        for seed in (0, 6101, 6102, 6103, 6104):
            ids, n = writer.generate(prefixes, LIMIT, float(seed != 0), seed)
            pixels = np.concatenate(
                [
                    writer.alphabet.cells[piece[:m]]
                    for piece, m in zip(ids, n, strict=True)
                ]
            )
            offsets = np.cumsum(np.r_[0, n])
            if seed == 0:
                from scripts.evaluate_passage_selector import read_array

                with ZipFile(ARCHIVE) as original:
                    assert np.array_equal(pixels, read_array(original, "long/pixels"))
                    assert np.array_equal(offsets, read_array(original, "long/offsets"))
            else:
                write_array(z, str(seed) + "/pixels", pixels)
                write_array(z, str(seed) + "/offsets", offsets)
            strings = [
                "".join(inverse[x] for x in a[:m]) for a, m in zip(ids, n, strict=True)
            ]
            flags, eligible = measure(rows, strings, n, np.zeros((len(n), 1)))
            scores = {
                k: int(v[eligible[k]].sum()) if k in eligible else int(v.sum())
                for k, v in flags.items()
                if k != "bits"
            }
            receipt[str(seed)] = {
                **scores,
                "spelling": spelling(strings, n < LIMIT, vocabulary),
                "first": strings[0],
            }
    return receipt


@torch.inference_mode()
def option(writer, prefix, word, lut):
    seq = text_ids(prefix + word, lut)
    start = len(prefix) - 1
    contexts = np.lib.stride_tricks.sliding_window_view(
        np.pad(seq, (ORDER - 1, 0), constant_values=-1), ORDER
    )[start:-1]
    prior = writer.law.logp[writer.law.lookup(contexts)]
    x = field_features(seq, writer.alphabet, writer.horizon)[start:-1]
    logits = (
        writer.net(
            torch.from_numpy(x).to(writer.device),
            torch.from_numpy(prior).to(writer.device),
        )
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    return float(
        (
            logits[np.arange(len(word)), seq[start + 1 :]] - logsumexp(logits, axis=1)
        ).mean()
    )


def causal(writer, rows):
    lut = writer.alphabet.text_table()
    terms = {}
    scores = np.zeros((len(rows), 2, 2))
    for i, row in enumerate(rows):
        connector = " because " if row["ask"] == "cause" else ", so "
        premise = normalized(row["premise"]).rstrip(".!?")
        for j, answer in enumerate(row["choices"]):
            choice = normalized(answer)
            if choice.split()[0] in LOWER:
                choice = choice[:1].lower() + choice[1:]
            for k, p in enumerate((premise + connector, connector)):
                if (p, choice) not in terms:
                    terms[p, choice] = option(writer, p, choice, lut)
                scores[i, j, k] = terms[p, choice]
    labels = np.array([r["label"] for r in rows])
    result = {}
    for k, raw in (
        ("conditional", scores[:, :, 0]),
        ("calibrated", scores[:, :, 0] - scores[:, :, 1]),
    ):
        gap = (
            raw[np.arange(len(labels)), labels]
            - raw[np.arange(len(labels)), 1 - labels]
        )
        ok = gap > 1e-4
        result[k] = {
            "correct": int(ok.sum()),
            "ties": int((abs(gap) <= 1e-4).sum()),
            "both": int((ok[:500] & ok[500:]).sum()),
        }
    return scores, result


def main():
    configure_cuda_cli()
    torch.set_num_threads(2)
    if SAMPLES.exists() or (EVID / "decoding.json").exists():
        raise RuntimeError("A frozen result exists")
    rows = questions()["balanced"]
    results = {}
    arrays = {}
    with gpu_owner():
        for arm in ("long", "short"):
            writer = FieldWriter(arm, "cuda")
            if arm == "long":
                sampling = sample(writer)
            arrays[arm], results[arm] = causal(writer, rows)
    assert results["short"]["calibrated"]["ties"] == 1000
    np.savez_compressed(EVID / "premise_scores.npz", **arrays)
    put(
        EVID / "decoding.json",
        {
            "sampling": sampling,
            "balanced": results,
            "sample_sha256": sha(SAMPLES.read_bytes()),
            "scores_sha256": sha((EVID / "premise_scores.npz").read_bytes()),
        },
    )


if __name__ == "__main__":
    main()
