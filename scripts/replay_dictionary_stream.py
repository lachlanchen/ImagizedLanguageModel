"""Replay public output images from pixel inputs and compare the causal fit with a count model."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from ilm.visual_lm.dictionary_stream import strip
from scripts.adapt_dictionary_questions import ARCHIVE as TRANSFER
from scripts.etym.dictionary_parts import sha
from scripts.etym.dictionary_stream import RESULTS, WEIGHTS, WORK
from scripts.evaluate_dictionary_stream import ARCHIVE
from scripts.train_dictionary_parts import write_json
from scripts.write_dictionary_stream import Writer

REPLAYS = ARCHIVE.with_name("dictionary_stream_replays.zip")


def unpack(archive, name):
    with Image.open(BytesIO(archive.read(name))) as im:
        gray = np.asarray(im.convert("L"))
    return (255 - gray).reshape(32, -1, 32).transpose(1, 0, 2).copy()


def bigram(windows):
    train, test = windows
    freq = Counter("".join(w for _, w in train))
    vocab = sorted(freq, key=lambda c: (-freq[c], c))[:512]
    ids = {c: i for i, c in enumerate(vocab)}
    # Count transitions within training windows only, sharing one unknown previous shape.
    table = np.zeros((513, 512), np.int64)
    for _, w in train:
        for a, b in zip(w, w[1:]):
            if b in ids:
                table[ids.get(a, 512), ids[b]] += 1
    base = np.array([freq[c] for c in vocab], dtype=float)
    smoothed = table + 32 * base / base.sum()
    bits = -np.log2(smoothed / smoothed.sum(1, keepdims=True))
    terms = [
        bits[ids.get(a, 512), ids[b]]
        for _, w in test
        for a, b in zip(w, w[1:])
        if b in ids
    ]
    return dict(scored=len(terms), bits=float(np.mean(terms)))


@torch.inference_mode()
def run():
    dest = RESULTS / "replay.json"
    if dest.exists():
        raise FileExistsError("Replay already completed")
    torch.set_num_threads(3)
    net = Writer()
    result = {
        "bigram": bigram(json.loads((WORK / "corpus.json").read_text())["lm"]),
        "checks": {},
    }
    base = load_file(str(WEIGHTS / "reader.safetensors"))
    for name in ("repeated", "varied"):
        alt = load_file(str(WEIGHTS / (name + ".safetensors")))
        assert all(
            torch.equal(v, alt[k])
            for k, v in base.items()
            if not k.startswith(("boundary.", "question_gru."))
        )
    examples = []
    modes = set()
    tmp = REPLAYS.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as clips:
        for source, arms in (
            (ARCHIVE, ("reader",)),
            (TRANSFER, ("repeated", "varied")),
        ):
            with ZipFile(source) as z:
                records = json.loads(z.read("records.json"))

                @lru_cache(maxsize=128)
                def physical(name):
                    return unpack(z, name)

                features = {}

                def batch(paths):
                    seq = []
                    for name in paths:
                        row = []
                        for pix in physical(name):
                            key = pix.tobytes()
                            if key not in features:
                                features[key] = len(features)
                            row.append(features[key])
                        seq.append(row)
                    lengths = torch.tensor(list(map(len, seq)))
                    idx = torch.zeros((len(seq), int(lengths.max())), dtype=torch.long)
                    for i, r in enumerate(seq):
                        idx[i, : len(r)] = torch.tensor(r)
                    return idx, lengths

                for arm in arms:
                    net = Writer(arm=arm)
                    samples = [r for r in records if r.get("arm", "reader") == arm]
                    eye = torch.empty((0, 256))
                    count = errors = 0
                    for start in range(0, len(samples), 64):
                        part = samples[start : start + 64]
                        pages, plen = batch([r["page"] for r in part])
                        asks = [
                            batch([r["questions"][k] for r in part]) for k in (0, 1)
                        ]
                        if len(features) > len(eye):
                            first = len(eye)
                            pending = np.stack(
                                [
                                    np.frombuffer(k, np.uint8).reshape(32, 32)
                                    for k, v in features.items()
                                    if v >= first
                                ]
                            )
                            values = torch.cat(
                                [
                                    net.net.optical(torch.from_numpy(p))
                                    for p in np.array_split(
                                        pending, 1 + len(pending) // 128
                                    )
                                ]
                            )
                            eye = values if first == 0 else torch.cat((eye, values))
                        choices = [
                            net.net.choose(
                                net.net.spans(eye[pages], plen, eye[ids], lens)
                            ).tolist()
                            for ids, lens in asks
                        ]
                        for j, r in enumerate(part):
                            page = physical(r["page"])
                            emitted = [
                                page[a : b + 1]
                                for a, b in (choices[k][j] for k in (0, 1))
                            ]
                            hits = [
                                np.array_equal(x, physical(key))
                                for x, key in zip(emitted, r["output"])
                            ]
                            errors += 2 - sum(hits)
                            count += 2
                            good = all(
                                np.array_equal(x, physical(key))
                                for x, key in zip(emitted, r["target"])
                            )
                            group = (r["lang"], good)
                            if (
                                arm == "varied"
                                and r["probe"].startswith("new_")
                                and group not in modes
                            ):
                                modes.add(group)
                                prefix = f"{r['lang']}-{'hit' if good else 'miss'}"
                                for k, x in enumerate(emitted):
                                    buf = BytesIO()
                                    strip(x).save(buf, format="PNG")
                                    clips.writestr(
                                        prefix + f"-out{k}.png", buf.getvalue()
                                    )
                                    for typ in ("target", "questions"):
                                        clips.writestr(
                                            prefix + f"-{typ}{k}.png", z.read(r[typ][k])
                                        )
                                clips.writestr(prefix + "-page.png", z.read(r["page"]))
                                examples.append(
                                    dict(
                                        prefix=prefix,
                                        lang=r["lang"],
                                        head=r["head"],
                                        source_id=r["source_id"],
                                        good=good,
                                        probe=r["probe"],
                                        component=next(
                                            (
                                                k
                                                for k, x in enumerate(emitted)
                                                if not np.array_equal(
                                                    x, physical(r["target"][k])
                                                )
                                            ),
                                            0,
                                        ),
                                    )
                                )
                    result["checks"][arm] = dict(answers=count, pixel_mismatch=errors)
                if source == ARCHIVE:
                    clips_read = json.loads(z.read("continuations.json"))
                    matches = 0
                    for i, r in enumerate(clips_read):
                        out = net.write(physical(r["prefix"]), 16)
                        matches += np.array_equal(out, physical(r["output"]))
                        if i == 0:
                            buf = BytesIO()
                            strip(out).save(buf, format="PNG")
                            clips.writestr("continuation-output.png", buf.getvalue())
                            for k in ("prefix", "target"):
                                clips.writestr(
                                    "continuation-" + k + ".png", z.read(r[k])
                                )
                    result["continuations"] = dict(
                        n=len(clips_read), exact_replay=matches
                    )
        clips.writestr("examples.json", json.dumps(examples, ensure_ascii=False))
    tmp.replace(REPLAYS)
    result["examples"] = examples
    result["archive"] = sha(REPLAYS)
    write_json(dest, result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
