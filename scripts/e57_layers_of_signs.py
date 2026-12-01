"""E57 (references/layers_of_signs_protocol.md): layers of signs. The count system of
E14, unchanged, is built over the words of the English training text (a word is what
stands between two spaces) and joined, word by word, with the registered letter
system of E47: P = (1 - a) P_word + a P_letters. Meaning images at the word layer are
those of E34 with words for characters. Scored on the test split in bits per character.

Writes references/evidence/e57_layers_of_signs/result.json and pages.npz (sums over each page of 64 words).
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
import e47_english as e47  # noqa: E402
from ilm.reader import Reader  # noqa: E402

EVID = ROOT / "references/evidence/e57_layers_of_signs"
SHARES, PAGE, SEED, DRAWS = (0.05, 0.1, 0.2), e14.CTX, 57, 2000


def letter_bits(letter, text):
    """The registered letter system's bits for every character it scores: element p - 1 is for the character at offset p."""
    index = {c: i for i, c in enumerate(letter.vocab)}
    ids = np.array([index.get(c, 0) for c in text], np.int64)
    feat = letter._features(ids)
    prob, kind = letter._copy_features(ids)
    return letter._bits(feat, prob, kind).reshape(-1), e14.apply(feat, letter.par, len(letter.vocab)).reshape(-1)


def word_bits(system, ids, copy_memory=True):
    feat = system._features(ids)
    if not copy_memory:
        return e14.apply(feat, system.par, len(system.vocab)).reshape(-1)
    prob, kind = system._copy_features(ids)
    return system._bits(feat, prob, kind).reshape(-1)


def lay_out(text, ids, new, n_letters, n_words):
    """The words scored by both layers: their places, lengths and whether they were seen in training."""
    D = text.split(" ")
    start = np.cumsum([0] + [len(w) + 1 for w in D])[:-1]
    L = np.array([len(w) for w in D])
    k = np.arange(1, n_words + 1)
    k = k[(start[k] >= 1) & (start[k] + L[k] <= n_letters)]  # the word is a target of the word system; its characters and its gap are targets of the letter system
    return k, start[k], L[k], ids[k] != new


def joined(word, known, letters, a):
    """Bits of every word under both routes: (1 - a) P_word + a P_letters; a word never seen has P_word = 0."""
    return -np.log2((1 - a) * np.where(known, 2.0 ** (-word), 0.0) + a * 2.0 ** (-letters))


def interval(num_a, num_b, chars, page, draws=DRAWS, seed=SEED):
    """95% interval of (sum a - sum b) / characters, resampling pages of 64 words."""
    pages = np.unique(page)
    where = np.searchsorted(pages, page)
    da = np.bincount(where, weights=num_a - num_b, minlength=len(pages))
    dc = np.bincount(where, weights=chars, minlength=len(pages))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(pages), size=(draws, len(pages)))
    stat = da[pick].sum(1) / dc[pick].sum(1)
    return dict(mean=float(da.sum() / dc.sum()), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *m: print(*m, round(time.time() - t0), "s", flush=True)
    train, dev, test = (e47.text_of(k) for k in ("train", "validation", "test"))
    letter = Reader.load(ROOT / "models/reader_en")
    vocab = {}
    for w in train.split(" "):
        vocab.setdefault(w, len(vocab))
    new = len(vocab)
    words = list(vocab) + ["<new>"]
    enc = lambda t: np.array([vocab.get(w, new) for w in t.split(" ")], np.int64)
    tr, dv, te = enc(train), enc(dev), enc(test)
    plain = Reader.build(tr, words, dv, copy=True, log=lambda m: log(" ", m))
    imaged = Reader.build(tr, words, dv, copy=True, page=True, log=lambda m: log(" ", m))
    has_image = imaged.topic is not None
    log("word systems built; image kept:", has_image)
    shuffled = None
    if has_image:
        shuffled = copy.copy(imaged)
        perm = np.random.default_rng(SEED).permutation(len(imaged.topic["anchor"]))
        shuffled.topic = dict(imaged.topic, table=imaged.topic["table"][perm])  # each word is given another word's image

    def score(text, ids):
        lb, lplain = letter_bits(letter, text)
        arms = dict(counts=word_bits(plain, ids, copy_memory=False), copy=word_bits(plain, ids))
        if has_image:
            arms["image"] = word_bits(imaged, ids)
            arms["shuffled"] = word_bits(shuffled, ids)
        k, start, L, known = lay_out(text, ids, new, len(lb), len(arms["copy"]))
        cs, csp = np.concatenate([[0], np.cumsum(lb)]), np.concatenate([[0], np.cumsum(lplain)])
        return dict(k=k, L=L, known=known, page=(k - 1) // PAGE, letters=cs[start + L] - cs[start - 1], letters_plain=csp[start + L] - csp[start - 1], **{name: b[k - 1] for name, b in arms.items()})

    D = score(dev, dv)
    log("development text scored")
    dev_chars = float((D["L"] + 1).sum())
    dev_table = {name: {str(a): float(joined(D[name], D["known"], D["letters"], a).sum() / dev_chars) for a in SHARES} for name in ("counts", "copy", "image", "shuffled") if name in D}
    a = min(SHARES, key=lambda s: dev_table["copy"][str(s)])  # the share is chosen on development text for the system without images and used for every arm
    T = score(test, te)
    log("test text scored")
    chars = (T["L"] + 1).astype(np.float64)
    total = float(chars.sum())
    J = {name: joined(T[name], T["known"], T["letters"], a) for name in ("counts", "copy", "image", "shuffled") if name in T}
    bpc = lambda bits: float(bits.sum() / total)
    known = T["known"]
    res = dict(protocol="references/layers_of_signs_protocol.md", page_words=PAGE, share_letter_route=a, shares_tried=SHARES, development=dict(characters=int(dev_chars), joined_bits_per_character=dev_table),
               training=dict(characters=len(train), words=int(len(tr)), distinct_words=new), word_system=dict(plain=plain.info, with_image=imaged.info, image_kept=bool(has_image)),
               test=dict(words=int(len(known)), characters=int(total), pages=int(len(np.unique(T["page"]))), new_words=float((~known).mean()),
                         letters=bpc(T["letters"]), letters_without_copy=bpc(T["letters_plain"]),
                         joined={name: bpc(b) for name, b in J.items()},
                         word_route_bits_per_word_on_known={name: float(T[name][known].mean()) for name in J},
                         letters_bits_per_word=float(T["letters"].mean()), letters_bits_per_word_on_known=float(T["letters"][known].mean()), letters_bits_per_word_on_new=float(T["letters"][~known].mean()),
                         joined_bits_per_word_on_new=float(J["copy"][~known].mean()), joined_bits_per_word_on_known=float(J["copy"][known].mean()),
                         share_of_words_where_word_route_is_better=float((np.where(known, T["copy"], np.inf) < T["letters"]).mean())))
    P = T["page"]
    res["differences"] = dict(joined_minus_letters=interval(J["copy"], T["letters"], chars, P), copy_at_word_layer=interval(J["copy"], J["counts"], chars, P),
                              copy_at_letter_layer=interval(T["letters"], T["letters_plain"], chars, P))
    if has_image:
        res["differences"].update(image_minus_none=interval(J["image"], J["copy"], chars, P), shuffled_minus_none=interval(J["shuffled"], J["copy"], chars, P), image_joined_minus_letters=interval(J["image"], T["letters"], chars, P))
    d = res["differences"]
    best = J["image"] if has_image else J["copy"]
    res["test"]["joined_best"] = bpc(best)
    res["predictions"] = dict(two_layers_better=bool(bpc(J["copy"]) <= 1.80 and d["joined_minus_letters"]["mean"] <= -0.30 and d["joined_minus_letters"]["hi"] < 0),
                              copying_belongs_below=bool(-d["copy_at_word_layer"]["mean"] < 0.005),
                              meaning_at_the_word_layer=bool(has_image and d["image_minus_none"]["mean"] <= -0.004 and d["image_minus_none"]["hi"] < 0),
                              new_words_cost_the_share=bool(res["test"]["joined_bits_per_word_on_new"] > res["test"]["letters_bits_per_word_on_new"]),
                              shuffled_images_gain_nothing=bool(has_image and d["shuffled_minus_none"]["mean"] >= 0))
    p = res["predictions"]
    res["decisions"] = dict(meaning_is_one_layer_up=bool(p["two_layers_better"] and p["meaning_at_the_word_layer"]), page_image_kept_at_word_layer=bool(p["meaning_at_the_word_layer"]))
    res["seconds"] = round(time.time() - t0)
    pages = np.unique(P)
    per_page = lambda v: np.bincount(np.searchsorted(pages, P), weights=np.asarray(v, np.float64), minlength=len(pages))  # sums over each page of 64 words: what the intervals are made from
    np.savez_compressed(EVID / "pages.npz", page=pages, characters=per_page(chars), words=per_page(np.ones(len(P))).astype(np.int64), new_words=per_page(~known).astype(np.int64), letters=per_page(T["letters"]),
                        **{f"word_{k}": per_page(T[k]) for k in J}, **{f"joined_{k}": per_page(v) for k, v in J.items()})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(test=res["test"], differences=d, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    main()
