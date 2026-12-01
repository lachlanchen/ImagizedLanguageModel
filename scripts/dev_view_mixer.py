"""Development (not a registered test): the online mixer over counted views (`ilm/mixer.py`) on the
English validation text, against the count system and a reference compressor. en: English validation text; mm: the development
slice of MiniMind's text; zh: Chinese Wikipedia development text.
    python3 scripts/dev_view_mixer.py en|mm|zh <training characters, 0 for all> [setting=value ...]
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


def english(n_train, part="validation", n_eval=262144):
    import e47_english as e47

    train, held = e47.text_of("train"), e47.text_of(part)
    train, held = train[-n_train:] if n_train else train, held[:n_eval]
    vocab = sorted(set(train))
    index = {c: i + 1 for i, c in enumerate(vocab)}
    vocab = ["<new>"] + vocab
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    return enc(train), enc(held), vocab


def minimind(n_train, n_eval=262144):
    M = ROOT / "data/minimind"
    train, held = (M / "train.txt").read_text(encoding="utf-8"), (M / "dev.txt").read_text(encoding="utf-8")
    train, held = train[-n_train:] if n_train else train, held[:n_eval]
    vocab = sorted(set(train))
    index = {c: i + 1 for i, c in enumerate(vocab)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int64)
    return enc(train), enc(held), ["<new>"] + vocab


def wikipedia(n_train, n_eval=262144):
    Z = ROOT / "data/zh_glyph"
    train, held = np.load(Z / "train.npy").astype(np.int64), np.load(Z / "dev.npy").astype(np.int64)
    train, held = train[-n_train:] if n_train else train, held[:n_eval]
    return train, held, [str(i) for i in range(int(max(train.max(), held.max())) + 1)]


def main():
    what, n_train = sys.argv[1], int(sys.argv[2])
    opt = dict(a.split("=") for a in sys.argv[3:])
    tr, he, vocab = dict(en=english, mm=minimind, zh=wikipedia)[what](n_train)
    n = len(vocab)
    counts = np.bincount(tr, minlength=n)
    kind = opt.get("tree", "frequency")
    tree = mixer.tree_by_frequency(counts) if kind == "frequency" else mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n))
    orders = tuple(range(1, int(opt.get("orders", 6)) + 1))
    skips = json.loads(opt.get("skips", "[]"))
    classes = json.loads(opt.get("classes", "[]"))
    words = json.loads(opt.get("words", "[1,2,3]" if what == "en" else "[]"))
    table = mixer.views(orders=orders, skips=[tuple(s) for s in skips], classes=[tuple(tuple(c) for c in cl) for cl in classes], words=words)
    ids = np.concatenate([tr, he])
    t0 = time.process_time()
    bits = mixer.run(ids, tree, table, letter=mixer.letters_of(vocab) if what == "en" else None, bits=int(opt.get("bits", 22)), high=int(opt.get("high", 0)), anchor=int(opt.get("anchor", 2)),
                     limit=int(opt.get("limit", 30)), fold=int(opt.get("fold", 1)), lr_mix=float(opt.get("lr", 0.002)), lr_unit=float(opt.get("lrc", 0.004)), match_min=int(opt.get("match", 8)),
                     refine=opt.get("refine", "1") == "1")
    print(json.dumps(dict(train=len(tr), held=len(he), views=len(table["chain"]), mean_questions=float(tree["length"][he].mean()), held_bits_per_character=float(bits[len(tr):].mean()),
                          train_bits_per_character=float(bits[: len(tr)].mean()), cpu_seconds=round(time.process_time() - t0, 1), **opt)), flush=True)


if __name__ == "__main__":
    main()
