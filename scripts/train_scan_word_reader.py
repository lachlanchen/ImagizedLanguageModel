"""Train the proportional word-strip reader and measure transcription and dictionary output."""

import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from ilm.visual_lm.word_strip import WordStrip, normalize_strip
from scripts.etym.dictionary_parts import MODEL, RELEASE, W, H, canvas, read_json, sha
from scripts.etym.prepare_reference_shelf import PRIVATE
from scripts.train_dictionary_parts import EVID, write_json
from scripts.train_span_choice import gpu_owner
from scripts.write_dictionary_part import Reader


def frozen_parts(reader, words):
    # Recompose the canonical image from the predicted optical classes.
    out = []
    for i in range(0, len(words), 128):
        x = np.stack(
            [
                canvas(w) if 0 < len(w) <= 16 else np.zeros((H, W), np.uint8)
                for w in words[i : i + 128]
            ]
        )
        ids = reader.read(x, "en")
        out.extend(reader.labels[j][1] for j in ids)
    return out


def read_words(net, images):
    net.eval()
    return [
        w
        for i in range(0, len(images), 128)
        for w in net.spell(
            torch.tensor(images[i : i + 128], device="cuda")[:, None].float() / 255
        )
    ]


def canonical_input(im):
    # Direct comparator receives the observed word scaled into the original print frame.
    y, x = np.where(im > 48)
    if not len(x):
        return np.zeros((H, W), np.uint8)
    import cv2

    src = im[y.min() : y.max() + 1, x.min() : x.max() + 1]
    w = min(W, max(1, round(16 * src.shape[1] / src.shape[0])))
    dst = np.zeros((H, W), np.uint8)
    dst[7:23, -w:] = cv2.resize(src, (w, 16), interpolation=cv2.INTER_AREA)
    return dst


def score_shelf(net, reader, images, words, parts, key, old_direct=None):
    spell = read_words(net, images)
    pred = frozen_parts(reader, spell)
    direct = (
        np.stack([canonical_input(img) for img in images])
        if old_direct is None
        else old_direct
    )
    ids = reader.read(direct, "en")
    direct_pred = [reader.labels[j][1] for j in ids]
    ceiling = frozen_parts(reader, words)
    np.savez_compressed(
        PRIVATE / (key + "_scan_readings.npz"),
        words=words,
        expected=parts,
        read=spell,
        output=pred,
        direct=direct_pred,
        canonical=ceiling,
    )
    return dict(
        n=len(words),
        spelled=int((np.array(words) == spell).sum()),
        part=int((np.array(parts) == pred).sum()),
        direct=int((np.array(parts) == direct_pred).sum()),
        canonical=int((np.array(parts) == ceiling).sum()),
    )


def main():
    dest = EVID / "scan_reader.json"
    if dest.exists():
        raise FileExistsError("Frozen result exists")
    torch.manual_seed(261202)
    rng = np.random.default_rng(261202)
    with np.load(PRIVATE / "word_strip_training.npz") as z:
        words = z["words"]
        splits = z["splits"]
        source = z["ink"]
    with np.load(PRIVATE / "scan_test.npz") as z:
        verify = z["words"]
        verify_part = z["parts"]
        direct = z["direct"]
    with np.load(PRIVATE / "ayto_scan_test.npz") as z:
        ayto = z["words"]
        ayto_reserved = set(z["reserved"])
        ayto_part = z["parts"]
        ayto_ink = z["ink"]
    held = set(words[splits == "test"]) | set(verify) | ayto_reserved
    assert not set(words[splits == "train"]) & held
    extra = sorted(
        {r["word"] for r in read_json(RELEASE / "en.jsonl.gz") if r["split"] == "train"}
        - held
    )
    extra = rng.choice(extra, size=min(len(extra), 10000), replace=False)
    synthetic = np.stack(
        [normalize_strip(255 - canvas(w, int(rng.integers(4)))) for w in extra]
    )
    ink = np.concatenate([source[splits == "train"], synthetic])
    answers = list(words[splits == "train"]) + list(extra)
    targets = np.zeros((len(answers), 16), np.int64)
    for i, w in enumerate(answers):
        targets[i, : len(w)] = [ord(c) - 96 for c in w]
    real = int((splits == "train").sum())
    losses = []
    with gpu_owner():
        begin = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        x = torch.from_numpy(ink).cuda()
        y = torch.from_numpy(targets).cuda()
        lengths = torch.from_numpy((targets != 0).sum(1))
        net = WordStrip().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.001)
        for epoch in range(40):
            net.train()
            order = np.concatenate([np.arange(real), np.arange(len(ink))])
            rng.shuffle(order)
            total = torch.zeros((), device="cuda")
            opt.param_groups[0]["lr"] = (
                0.00008 + 0.00132 * (1 + math.cos(math.pi * epoch / 39)) / 2
            )
            for p in range(0, len(order), 128):
                idx = order[p : p + 128]
                inp = x[idx, None].float() / 255
                # A little variation in ink strength and line position from the same source.
                dy = int(rng.integers(-2, 3))
                dx = int(rng.integers(-1, 2))
                inp = torch.roll(inp, shifts=(dy, dx), dims=(2, 3))
                logits = net(inp)
                loss = F.ctc_loss(
                    logits.log_softmax(-1).transpose(0, 1),
                    y[idx],
                    torch.full((len(idx),), logits.shape[1], dtype=torch.long),
                    lengths[idx],
                    zero_infinity=False,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
                total += loss.detach() * len(idx)
            losses.append(float(total) / len(order))
            if epoch % 5 == 0:
                print(epoch + 1, losses[-1], flush=True)
        secs = time.monotonic() - begin
        peak = torch.cuda.max_memory_allocated()
        if secs > 1200 or peak > 12 * 2**30:
            raise RuntimeError("Resource ceiling exceeded")
        write_json(
            PRIVATE / "word_strip_fit.json",
            dict(seconds=secs, peak=peak, losses=losses),
        )
        target = MODEL / "scan_front.safetensors"
        tmp = target.with_suffix(".tmp")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            str(tmp),
        )
        tmp.replace(target)
        reader = Reader("two_faces", "cuda")
        selected = splits == "test"
        predicted = read_words(net, source[selected])
        np.savez_compressed(
            PRIVATE / "jin_fresh_readings.npz", words=words[selected], read=predicted
        )
        fresh = dict(
            n=int(selected.sum()), correct=int((words[selected] == predicted).sum())
        )
        seen = score_shelf(
            net,
            reader,
            np.stack([normalize_strip(255 - im) for im in direct]),
            verify,
            verify_part,
            "jin",
            direct,
        )
        external = score_shelf(net, reader, ayto_ink, ayto, ayto_part, "ayto")
        external["reserved"] = len(ayto_reserved)
    result = dict(
        jin_fresh=fresh,
        jin_parts=seen,
        ayto=external,
        real_train=real,
        distinct_real_train=len(set(answers[:real])),
        synthetic=len(extra),
        losses=losses,
        seconds=secs,
        peak=peak,
        parameters=sum(p.numel() for p in net.parameters()),
        weights=sha(target),
        criterion=bool(
            fresh["correct"] / fresh["n"] >= 0.75 and seen["part"] > seen["direct"]
        ),
    )
    write_json(dest, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
