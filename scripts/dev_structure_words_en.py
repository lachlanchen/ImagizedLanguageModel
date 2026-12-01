"""Development (not a registered test): sentence structure for English, found at the layer of words.

At the layer of letters the marks of `ilm.structure` add nothing in English (the best class found is the
space, which the word views already use). English puts meaning one layer up. Here the classes are found
among words (what stands between spaces, punctuation included), by the same counting over a tree of words
by company; the marks are kept per word and handed to the letter learner, which sees for every letter the
marks of the word being spelled, alone and together with the word so far.
    python3 scripts/dev_structure_words_en.py <training characters, 0 for all> [bits] [classes kept]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer, structure  # noqa: E402
import e47_english as e47  # noqa: E402
import e64_view_mixer as e64  # noqa: E402


def main():
    n_train = int(sys.argv[1])
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    keep = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    train, held = e47.text_of("train"), e47.text_of("validation")[:262144]
    train = train[-n_train:] if n_train else train
    text = train + held
    vocab = ["<new>"] + sorted(set(train))
    index = {c: i for i, c in enumerate(vocab)}
    ids = np.array([index.get(c, 0) for c in text], np.int64)
    counts = np.bincount(ids[: len(train)], minlength=len(vocab))
    # the layer of words: what stands between spaces; every character belongs to the word it is in, a space to the word before it
    words = text.split(" ")
    word_of = np.repeat(np.arange(len(words)), [len(w) + 1 for w in words])[: len(text)]
    n_train_words = int(word_of[len(train) - 1]) + 1
    wv = {}
    for w in words[:n_train_words]:
        wv.setdefault(w, len(wv) + 1)
    wid = np.array([wv.get(w, 0) for w in words], np.int64)
    wcounts = np.bincount(wid[:n_train_words], minlength=len(wv) + 1)
    t0 = time.process_time()
    wtree = mixer.tree_by_likeness(wcounts, mixer.neighbour_vectors(wid[:n_train_words], len(wv) + 1))
    found = structure.find_trackers(wid[: min(n_train_words, 1 << 20)], wtree, wcounts, keep=keep)
    names = [""] * (len(wv) + 1)
    for w, i in wv.items():
        names[i] = w
    print(f"{len(wv):,} words; {found['candidates']} classes of words scored in {time.process_time() - t0:.0f} CPU-seconds", flush=True)
    for key in ("since", "after"):
        for c in found[key]:
            top = sorted(c["members"], key=lambda i: -wcounts[i])[:12]
            print(f"  {key:<5} saves {c['saved']:.3f} bits  depth {c['depth']}  {100 * c['share']:.1f}% of the words  {len(c['members'])} words  e.g. " + " ".join(repr(names[i]) for i in top), flush=True)
    marks, _ = structure.tracker_marks(wid, found, len(wv) + 1)
    aux = marks[word_of]  # for every letter, the marks of the word being spelled
    views, col = [], 0
    for _ in found["since"]:
        views += [((col,), 0, ()), ((col,), 1, ()), ((col, col + 1), 0, ())]
        col += 2
    for _ in found["after"]:
        views += [((col,), 0, ()), ((col,), 1, ())]
        col += 1
    S = e64.ENGLISH
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(ids[: len(train)], len(vocab)))
    for name, a, extra in (("base", None, []), ("words' structure", aux, views)):
        table = mixer.views(**S["views"], aux=extra)
        t0 = time.process_time()
        m = mixer.Mixer(tree, table, letter=mixer.letters_of(vocab), page_sign=index["\n"], **dict(S["model"], bits=bits))
        got = m.read(ids, aux=a)[len(train):]
        del m
        print(json.dumps(dict(set=name, views=int(len(table["chain"])), bits_per_character=float(got.mean()), cpu_seconds=round(time.process_time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
