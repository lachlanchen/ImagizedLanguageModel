"""Development (not a registered test): the meaning of an English passage superposed from its words. The view mixer with
E64's settings for English (tables of 2^22 cells a view) reads the English training text and then the validation
text, learning throughout; against the same with the last k long words (five letters or more) superposed (`bag_words=k`).
    python3 scripts/dev_english_words_superposed.py 0 8 16 32
Results are appended to data/dev/english_words.jsonl.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e47_english as e47  # noqa: E402


def main():
    train, held = e47.text_of("train"), e47.text_of("validation")[:262144]
    vocab = ["<new>"] + sorted(set(train))
    index = {c: i for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    tr, he = enc(train), enc(held)
    ids = np.concatenate([tr, he])
    n = len(vocab)
    counts = np.bincount(tr, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    S = e64.ENGLISH
    for k in [int(a) for a in sys.argv[1:]]:
        t0 = time.process_time()
        m = mixer.Mixer(tree, mixer.views(**S["views"]), letter=mixer.letters_of(vocab), page_sign=index["\n"], bag_words=k, bag_bits=22, **dict(S["model"], bits=22))
        m.read(ids, 0, len(tr))
        got = m.read(ids, len(tr), len(ids))
        rec = dict(words_superposed=k, training_characters=int(len(tr)), bits_per_character=round(float(got.mean()), 4), cpu_seconds=round(time.process_time() - t0, 1))
        np.save(ROOT / f"data/dev/english_words_{k}.npy", got.astype(np.float32))
        print(json.dumps(rec), flush=True)
        with open(ROOT / "data/dev/english_words.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
