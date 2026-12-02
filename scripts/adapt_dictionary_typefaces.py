"""Matched continuation of the registered book reader in one or two typefaces."""

import json
import hashlib
import io
from zipfile import ZipFile, ZIP_DEFLATED
import math
import time
import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from scripts.etym.dictionary_parts import (
    ROOT,
    MODEL,
    typeface,
    coverage,
    DOMAINS,
    canvas,
    sha,
)
from scripts.evaluate_dictionary_parts import metrics, interval
from scripts.train_dictionary_parts import (
    SEED,
    BATCH,
    EVID,
    load_rows,
    write_json,
    prepare_arrays,
)
from scripts.train_span_choice import gpu_owner
from scripts.write_dictionary_part import Reader

ARCHIVE = ROOT / "publication/ilm-nature/evidence/dictionary_typeface_answers.zip"


def available(word, face):
    cmap = coverage(face, word.isascii())
    return all(ord(c) in cmap for c in word)


def fit(rows, labels):
    x, y, z = prepare_arrays(rows, labels)
    train = [r for r in rows if r["split"] == "train"]
    aux = np.stack(
        [canvas(r["word"], 2 if available(r["word"], 2) else 0) for r in train]
    )
    aux = torch.from_numpy(aux).cuda()
    en, zh = np.flatnonzero(~z), np.flatnonzero(z)
    info = {
        "other_face_unavailable": sum(not available(r["word"], 2) for r in train),
        "parent": sha(MODEL / "book_warm.safetensors"),
        "arms": {},
    }
    for arm in ["one_face", "two_faces"]:
        readers = Reader("book_warm", "cuda")
        net = readers.net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.002)
        rng = np.random.default_rng(SEED + 1)
        losses = []
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for epoch in range(8):
            order = np.concatenate([en, np.tile(zh, 6)])
            rng.shuffle(order)
            sel = rng.random(len(order)) < 0.5
            opt.param_groups[0]["lr"] = (
                0.00004 + 0.00026 * (1 + math.cos(math.pi * epoch / 7)) / 2
            )
            total = torch.zeros((), device="cuda")
            for pos in range(0, len(order), BATCH):
                idx = torch.from_numpy(order[pos : pos + BATCH]).cuda()
                inp = x[idx]
                if arm == "two_faces":
                    alt = torch.from_numpy(sel[pos : pos + BATCH]).cuda()
                    inp = torch.where(alt[:, None, None], aux[idx], inp)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(inp[:, None].float() / 255), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            losses.append(float(total) / len(order))
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated()
        if peak > 16 * 2**30 or elapsed > 600:
            raise RuntimeError("Budget exceeded")
        target = MODEL / (arm + ".safetensors")
        temp = target.with_suffix(".tmp")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            str(temp),
        )
        temp.replace(target)
        info["arms"][arm] = dict(
            losses=losses, seconds=elapsed, peak_bytes=peak, weights=sha(target)
        )
        print(arm, elapsed, flush=True)
    info["font_hashes"] = {
        str(typeface(f, latin)[0].name): sha(typeface(f, latin)[0])
        for f in [2, 3]
        for latin in [True, False]
    }
    return info


def evaluate(rows, labels):
    readers = {arm: Reader(arm) for arm in ["one_face", "two_faces"]}
    outputs = []
    seen = set()
    results = {}
    tmp = ARCHIVE.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:

        def store(ink):
            h = hashlib.sha256(ink.tobytes()).hexdigest()
            if h not in seen:
                buf = io.BytesIO()
                Image.fromarray(255 - ink).save(buf, format="PNG")
                z.writestr("ink/" + h + ".png", buf.getvalue())
                seen.add(h)
            return h

        for domain in DOMAINS:
            pool = [r for r in rows if r["domain"] == domain and r["split"] == "test"]
            for face in [0, 1, 3]:
                selected = [r for r in pool if available(r["word"], face)]
                truth = np.array([labels.index((domain, r["part"])) for r in selected])
                x = np.stack([canvas(r["word"], face) for r in selected])
                pred = {
                    arm: np.concatenate(
                        [
                            reader.read(x[i : i + 256], domain)
                            for i in range(0, len(x), 256)
                        ]
                    )
                    for arm, reader in readers.items()
                }
                tag = domain + "-" + {0: "sans", 1: "serif", 3: "transfer"}[face]
                result = {
                    arm: metrics(selected, truth, idx) for arm, idx in pred.items()
                }
                delta = (pred["two_faces"] == truth).astype(float) - (
                    pred["one_face"] == truth
                )
                result.update(
                    omitted=len(pool) - len(selected),
                    paired95=interval(selected, delta),
                    delta=float(delta.mean()),
                )
                results[tag] = result
                for i, r in enumerate(selected):
                    rec = {
                        "condition": tag,
                        "word": r["word"],
                        "part": r["part"],
                        "source": store(x[i]),
                        "reference": store(readers["two_faces"].images[truth[i]]),
                    }
                    for arm, ids in pred.items():
                        rec[arm] = store(readers[arm].images[ids[i]])
                        rec[arm + "_part"] = labels[ids[i]][1]
                    outputs.append(rec)
        z.writestr(
            "predictions.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in outputs),
        )
    tmp.replace(ARCHIVE)
    for d in DOMAINS:
        results[d + "-passes"] = bool(
            results[d + "-transfer"]["paired95"][0] > 0
            and results[d + "-sans"]["delta"] >= -0.02
        )
    return results


def main():
    result = EVID / "adaptation.json"
    if result.exists() or ARCHIVE.exists():
        raise FileExistsError("Completed evaluation exists")
    torch.set_num_threads(4)
    rows, labels = load_rows()
    with gpu_owner():
        info = fit(rows, labels)
    facts = evaluate(rows, labels)
    write_json(result, dict(fit=info, conditions=facts, pixels=sha(ARCHIVE)))
    print(json.dumps(facts), flush=True)


if __name__ == "__main__":
    main()
