"""Development, English: the field of meaning images on letters (validation text only; the test split is not read).

The learner of E64 for English (letters as signs, word views) reads the training text once and then the validation
text, going on learning; bits per character of the validation text. Arms, joined by "+":

    plain      E64's settings (tables of 2^22 cells here, to run beside other work)
    field      the signs' vectors at four time scales, learned while reading (16 places), read through each sign's gains
    slow       with field: time scales 0.9, 0.98, 0.995, 0.999 (a letter is a small step of an English passage)
    pairsB     with field: pairs of signs with vectors of their own (2^B)
    triplesB   with field: runs of three
    wordsB     with field: every finished word adds a learned vector of its own (2^B, hashed by the word)
    dimD       the field's vectors D numbers a side (64 by default)

    python3 -W ignore scripts/dev_field_english.py plain
    python3 -W ignore scripts/dev_field_english.py field+words18
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e47_english as e47  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

OUT = ROOT / "data/dev/english"


def main():
    arm = sys.argv[1]
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 22
    parts = arm.split("+")
    OUT.mkdir(parents=True, exist_ok=True)
    train, valid = e47.text_of("train"), e47.text_of("validation")
    vocab = ["<new>"] + sorted(set(train))
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    tr, va, n = enc(train), enc(valid), len(vocab)
    ids = np.concatenate([tr, va])
    counts = np.bincount(tr, minlength=n)
    S = e64.ENGLISH
    extra = {}
    if "field" in parts:
        dim = next((int(x[3:]) for x in parts if x.startswith("dim")), 64)
        extra.update(field_vectors=mixer.neighbour_vectors(tr, n, dim=dim), field_scales=(0.9, 0.98, 0.995, 0.999) if "slow" in parts else (0.5, 0.9, 0.98, 0.995),
                     field_rate=0.1, field_learn=16, field_vector_rate=0.01, field_sign_gain=True)
        for x in parts:
            if x.startswith("pairs"):
                extra["field_pairs"] = int(x[5:])
            if x.startswith("triples"):
                extra["field_triples"] = int(x[7:])
            if x.startswith("words"):
                extra["field_words"] = int(x[5:])
    t0 = time.process_time()
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n)), mixer.views(**S["views"]), letter=mixer.letters_of(vocab), page_sign=index["\n"], **dict(S["model"], bits=bits), **extra)
    first = m.read(ids, 0, len(tr))
    got = m.read(ids, len(tr), len(ids))
    rec = dict(arm=arm, bits=bits, training_bits_per_character=round(float(first.mean()), 4), validation_bits_per_character=round(float(got.mean()), 4),
               cpu_seconds=round(time.process_time() - t0), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    print(json.dumps(rec), flush=True)
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
