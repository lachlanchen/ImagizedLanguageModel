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
    if kind == "frequency":
        tree = mixer.tree_by_frequency(counts)
    else:  # likeness: by the company a sign keeps; visual: by the shape of its glyph; both: the two side by side
        parts = []
        if kind in ("likeness", "both"):
            parts.append(mixer.neighbour_vectors(tr, n))
        if kind in ("visual", "both"):
            G = np.load(ROOT / "data/zh_glyph/glyphs.npy")[:n].reshape(n, -1).astype(np.float64) / 255.0
            G -= G.mean(0)
            U, S, _ = np.linalg.svd(G, full_matrices=False)
            V = U[:, :64] * S[:64]
            parts.append(float(opt.get("visual_weight", 1.0)) * V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9))
        tree = mixer.tree_by_likeness(counts, np.concatenate(parts, axis=1))
    ids = np.concatenate([tr, he])
    orders = tuple(range(1, int(opt.get("orders", 6)) + 1))
    skips = json.loads(opt.get("skips", "[]"))
    classes = json.loads(opt.get("classes", "[]"))
    words = json.loads(opt.get("words", "[1,2,3]" if what == "en" else "[]"))
    keep, with_last = int(opt.get("recent", 0)), int(opt.get("recent_with_last", 0))
    rw, rww = int(opt.get("recent_words", 0)), int(opt.get("recent_words_with_word", 0))
    aux, pages = None, [(w, tuple(back)) for w, back in json.loads(opt.get("page_views", "[[0,[]],[0,[1]],[0,[1,2]]]"))] if "page" in opt else []
    page_sign = (vocab.index("\n") if what != "zh" else 20994) if opt.get("page") == "line" else -1
    stretches = [(w, tuple(back)) for w, back in json.loads(opt.get("stretch_views", "[[0,[]],[0,[1]],[0,[1,2]]]"))] if "stretch" in opt else []
    auxv, pairs = [], int(opt.get("pairs", 0))
    if pairs:  # the pairs of neighbouring content signs last met (words of two characters, more or less), as marks
        content = mixer.content_signs(counts, int(opt.get("common", 200)))
        both = np.zeros(len(ids), bool)
        both[1:] = (content[ids[1:]] > 0) & (content[ids[:-1]] > 0)
        marks = np.where(both, np.concatenate([[0], ids[:-1]]) * n + ids + 1, 0)
        aux = mixer.recent_marks(marks, pairs, int(opt.get("gap", 2)))
        auxv = [((k,), 0, ()) for k in range(pairs)] + [((k,), 0, (1,)) for k in range(int(opt.get("pairs_with_last", 0)))]
    table = mixer.views(orders=orders, skips=[tuple(s) for s in skips], classes=[tuple(tuple(c) for c in cl) for cl in classes], words=words, recent=keep, recent_with_last=with_last,
                        recent_words=rw, recent_words_with_word=rww, page=pages, stretch=stretches, aux=auxv)
    t0 = time.process_time()
    m = mixer.Mixer(tree, table, letter=mixer.letters_of(vocab) if what == "en" else None, content=mixer.content_signs(counts, int(opt.get("common", 200))) if keep else None,
                    page_sign=page_sign, page_len=int(opt["page"]) if opt.get("page", "line") != "line" else 512, stretch_len=int(opt.get("stretch", 2048)),
                    gap=int(opt.get("gap", 2)), word_min=int(opt.get("word_min", 5)), bits=int(opt.get("bits", 22)), high=int(opt.get("high", 0)), anchor=int(opt.get("anchor", 2)),
                    limit=int(opt.get("limit", 30)), fold=int(opt.get("fold", 1)), lr_mix=float(opt.get("lr", 0.002)), lr_unit=float(opt.get("lrc", 0.004)), match_min=int(opt.get("match", 8)),
                    refine=opt.get("refine", "1") == "1", first=float(opt.get("first", 0.25)))
    bits = m.read(ids, 0, len(tr), aux=aux)
    held = m.read(ids, len(tr), len(ids), aux=aux, learn=opt.get("frozen", "0") != "1")
    bits = np.concatenate([bits, held])
    if "write" in opt and what != "zh":
        out = m.write(ids, int(opt["write"]), temperature=float(opt.get("temperature", 0.8)))
        print(repr("".join(vocab[i] for i in ids[-80:])), "->", repr("".join(vocab[i] for i in out)))
    print(json.dumps(dict(train=len(tr), held=len(he), views=len(table["chain"]), mean_questions=float(tree["length"][he].mean()), held_bits_per_character=float(bits[len(tr):].mean()),
                          train_bits_per_character=float(bits[: len(tr)].mean()), cpu_seconds=round(time.process_time() - t0, 1), **opt)), flush=True)


if __name__ == "__main__":
    main()
