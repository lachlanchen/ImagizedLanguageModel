"""Evaluate both final fits by held family and archive the written bitmaps."""

from collections import Counter
import hashlib
import io
import json
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image
import torch
from scripts.etym.dictionary_parts import ROOT, MODEL, DOMAINS, canvas, sha
from scripts.train_dictionary_parts import EVID, load_rows, write_json
from scripts.write_dictionary_part import Reader

ARCHIVE = ROOT / "publication/ilm-nature/evidence/dictionary_part_answers.zip"


def metrics(rows, truth, pred):
    hit = truth == pred
    groups = np.unique(truth)
    return {
        "correct": int(hit.sum()),
        "n": len(hit),
        "accuracy": float(hit.mean()),
        "macro_recall": float(np.mean([hit[truth == y].mean() for y in groups])),
        "represented_labels": len(groups),
    }


def interval(rows, hit):
    groups, inv = np.unique([r["family"] for r in rows], return_inverse=True)
    gains = np.bincount(inv, weights=hit)
    counts = np.bincount(inv)
    rng = np.random.default_rng(416)
    out = []
    for _ in range(20):
        resample = rng.integers(len(groups), size=(100, len(groups)))
        out.extend(gains[resample].sum(1) / counts[resample].sum(1))
    return list(map(float, np.quantile(out, [0.025, 0.975])))


def main():
    if (EVID / "scores.json").exists() or ARCHIVE.exists():
        raise FileExistsError("Results already exist")
    rows, labels = load_rows()
    np.save(
        MODEL / "answers.npy",
        np.stack([canvas(w) for _, w in labels]),
        allow_pickle=False,
    )
    lookup = {k: i for i, k in enumerate(labels)}
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    readers = {arm: Reader(arm) for arm in ["supervised", "book_warm"]}
    data = {}
    meta = []
    stored = set()
    tmp = ARCHIVE.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:

        def archive(arr):
            key = hashlib.sha256(arr.tobytes()).hexdigest()
            if key not in stored:
                buf = io.BytesIO()
                Image.fromarray(255 - arr).save(buf, format="PNG")
                z.writestr("ink/" + key + ".png", buf.getvalue())
                stored.add(key)
            return key

        for domain in DOMAINS:
            test = [r for r in rows if r["domain"] == domain and r["split"] == "test"]
            train = [r for r in rows if r["domain"] == domain and r["split"] == "train"]
            counts = Counter(r["part"] for r in train)
            truth = np.array([lookup[domain, r["part"]] for r in test])
            top = counts.most_common(1)[0][0]
            if domain == "en":
                suffixes = sorted(counts, key=lambda k: (-len(k), -counts[k], k))
                textbase = np.array(
                    [
                        lookup[
                            domain,
                            next(
                                (
                                    s
                                    for s in suffixes
                                    if len(s) < len(r["word"]) and r["word"].endswith(s)
                                ),
                                top,
                            ),
                        ]
                        for r in test
                    ]
                )
            else:

                def feature(ink):
                    x = (
                        cv2.resize(ink[:, -32:], (16, 16), interpolation=cv2.INTER_AREA)
                        .astype("float32")
                        .reshape(-1)
                    )
                    return x / max(1.0, np.linalg.norm(x))

                vectors = np.stack([feature(canvas(r["word"])) for r in train])
                train_y = np.array([lookup[domain, r["part"]] for r in train])
            for face in [0, 1]:
                images = np.stack([canvas(r["word"], face) for r in test])
                preds = {}
                for arm, reader in readers.items():
                    preds[arm] = np.concatenate(
                        [
                            reader.read(images[i : i + 256], domain)
                            for i in range(0, len(images), 256)
                        ]
                    )
                preds["majority"] = np.full(len(test), lookup[domain, top])
                if domain == "en":
                    preds["longest_suffix"] = textbase
                else:
                    preds["nearest_print"] = train_y[
                        (np.stack([feature(im) for im in images]) @ vectors.T).argmax(1)
                    ]
                tag = domain + ("-serif" if face else "-sans")
                data[tag] = {arm: metrics(test, truth, pr) for arm, pr in preds.items()}
                gain = (preds["book_warm"] == truth).astype(float) - (
                    preds["supervised"] == truth
                )
                data[tag]["warm_minus_supervised"] = {
                    "accuracy": float(gain.mean()),
                    "paired95": interval(test, gain),
                }
                for i, r in enumerate(test):
                    row = {
                        "word": r["word"],
                        "family": r["family"],
                        "condition": tag,
                        "source": archive(images[i]),
                        "reference": archive(readers["book_warm"].images[truth[i]]),
                    }
                    for arm in readers:
                        idx = preds[arm][i]
                        row[arm] = archive(readers[arm].images[idx])
                        row[arm + "_part"] = labels[idx][1]
                    row["part"] = r["part"]
                    meta.append(row)
        z.writestr(
            "predictions.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in meta),
        )
    tmp.replace(ARCHIVE)
    write_json(
        EVID / "scores.json",
        dict(
            conditions=data,
            pixels=sha(ARCHIVE),
            gray_convention="Ink is 255 minus PNG grayscale",
            unique_rasters=len(stored),
        ),
    )
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
