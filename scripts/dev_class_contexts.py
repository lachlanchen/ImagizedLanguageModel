"""Development (not a registered test): contexts that are alike. Between "the last k signs" and "the last k+1 signs"
the mixer has nothing; here the further signs are kept by their class only (the first questions of their code by
company), so that a context never met is counted with the contexts that are like it.
    python3 scripts/dev_class_contexts.py mm|zh|tok <training signs, 0 for all> <set> [<set> ...]
Development text only (MiniMind's dev.txt, Chinese Wikipedia dev.npy). Results are appended to data/dev/class_contexts.jsonl.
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
import dev_view_mixer as dev  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

c = lambda depth, *back: tuple((d, depth) for d in back)
x = lambda *back: tuple((d, 0) for d in back)
SETS = {
    "none": [],
    "fill": [x(1) + c(6, 2), x(1, 2) + c(6, 3), x(1, 2, 3) + c(6, 4), x(1, 2, 3, 4) + c(6, 5)],  # one more sign, by its class
    "fill2": [x(1) + c(6, 2, 3), x(1, 2) + c(6, 3, 4), x(1, 2, 3) + c(6, 4, 5)],  # two more signs by class
    "kinds": [c(4, 1, 2, 3, 4), c(4, 1, 2, 3, 4, 5, 6), c(4, 1, 2, 3, 4, 5, 6, 7, 8)],  # the last signs by 16 kinds
    "classes": [c(8, 1, 2), c(8, 1, 2, 3), c(6, 1, 2, 3, 4), c(6, 1, 2, 3, 4, 5)],  # the last signs by 256 and 64 classes
    "last_kinds": [x(1) + c(4, 2, 3, 4), x(1) + c(4, 2, 3, 4, 5, 6), x(1, 2) + c(4, 3, 4, 5, 6)],
}
SETS["all"] = SETS["fill"] + SETS["kinds"] + SETS["classes"] + SETS["last_kinds"]


def material(what, n_train):
    if what == "tok":
        from transformers import AutoTokenizer

        M = ROOT / "data/minimind"
        tok = AutoTokenizer.from_pretrained(M / "MiniMind2-Small")
        text = (M / "dev.txt").read_text(encoding="utf-8")[:262144]
        tr = np.load(M / "train_tokens.npy").astype(np.int64)
        return (tr[-n_train:] if n_train else tr), np.asarray(tok(text, add_special_tokens=False)["input_ids"], np.int64), len(tok), len(text), tok("\n", add_special_tokens=False)["input_ids"][0]
    tr, he, vocab = dict(mm=dev.minimind, zh=dev.wikipedia)[what](n_train)
    page = vocab.index("\n") if what == "mm" else -1
    return tr, he, len(vocab), len(he), page


def main():
    what, n_train, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tr, he, n, chars, page = material(what, n_train)
    counts = np.bincount(tr, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    ids = np.concatenate([tr, he])
    S = e64.CHINESE
    for name in names:
        table = mixer.views(**S["views"], classes=SETS[name])
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, content=mixer.content_signs(counts), page_sign=page, **dict(S["model"], bits=22))
        m.read(ids, 0, len(tr))
        got = m.read(ids, len(tr), len(ids))
        rec = dict(text=what, training_signs=len(tr), set=name, views=int(len(table["chain"])), bits_per_character=round(float(got.sum() / chars), 4), cpu_seconds=round(time.process_time() - t0, 1))
        del m
        print(json.dumps(rec), flush=True)
        with open(ROOT / "data/dev/class_contexts.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
