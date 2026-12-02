"""A counting comparator for the dictionary glyph stream (claude-codex-link/README.md, request C2).

The view mixer of ilm/mixer.py reads the training windows of the dictionary language experiment once, on one CPU core,
and is then scored on the held windows at exactly the positions the recurrent predictor of
references/dictionary_stream_result.md is scored on: every glyph of a window after its first whose glyph is one of the
512 most frequent training glyphs. The stream is the transcription (glyph identities); nothing here reads pixels.

Each window is a passage of its own, closed by a separator sign. The mixer also has to predict where a window ends
(at most log2(65/64) = 0.022 bits a glyph) and spreads its probability over every glyph of the training windows rather
than the 512 classes, so the comparison is slightly unfavourable to it.

    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py                       both arms, default paths
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --arms plain          the counting learner alone
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --corpus X --out Y

Arms: `plain` (counted views, joined by units that learn; E64's settings for English with Latin-letter word views) and
`field` (the same with the field of meaning images as registered in E76/E77: the signs' vectors at four time scales,
learned while reading, read through each sign's gains, pairs of signs with vectors of their own, cleared at each
window's end). Each arm is reported frozen after its one pass over the training windows, and going on learning while
it reads the held windows (every glyph still predicted before it is learned from). Only aggregate numbers are written.
"""

import argparse
import copy
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402

SEP, NEW = 0, 1
FIELD = dict(field_scales=(0.5, 0.9, 0.98, 0.995), field_rate=0.1, field_learn=16, field_vector_rate=0.01, field_sign_gain=True, field_pairs=18, field_reset=True)


def stream(windows, index):
    """The windows as one sign stream, each closed by the separator; which positions are scored; each position's source."""
    ids, scored, source = [], [], []
    for src, w in windows:
        ids.extend(index.get(c, NEW) for c in w)
        ids.append(SEP)
        scored.extend([False] + [True] * (len(w) - 1) + [False])  # a window's first glyph is given, as for the recurrent predictor
        source.extend([src] * (len(w) + 1))
    return np.asarray(ids, np.int64), np.asarray(scored, bool), np.asarray(source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "artifacts/dictionary_stream_v1/corpus.json"))
    ap.add_argument("--out", default=str(ROOT / "references/evidence/dictionary_stream_v1/mixer_comparator.json"))
    ap.add_argument("--arms", nargs="+", default=["plain", "field"], choices=["plain", "field"])
    ap.add_argument("--bits", type=int, default=21, help="log2 of the cells of a view's table")
    ap.add_argument("--dim", type=int, default=64, help="numbers a side of the field's vectors")
    a = ap.parse_args()
    train, held = json.loads(Path(a.corpus).read_text())["lm"]
    counts_c = Counter("".join(w for _, w in train))
    classes = set(sorted(counts_c, key=lambda c: (-counts_c[c], c))[:512])  # the recurrent predictor's 512 target classes
    vocab = ["<sep>", "<new>"] + sorted(counts_c)
    index = {c: i for i, c in enumerate(vocab)}
    n = len(vocab)
    tr, _, _ = stream(train, index)
    he, he_scored, he_source = stream(held, index)
    eligible = he_scored & np.isin(he, [index[c] for c in classes])
    ids = np.concatenate([tr, he])
    counts = np.bincount(tr, minlength=n)
    letter = np.zeros(n, np.int64)  # word views over Latin letters only (a run of Chinese characters is not a word)
    seen = {}
    for i, c in enumerate(vocab):
        if len(c) == 1 and ord(c) < 0x250 and (c.isalpha() or c == "'"):
            letter[i] = seen.setdefault(c.lower(), len(seen) + 1)
    S = e64.ENGLISH
    table = mixer.views(**S["views"])
    res = dict(corpus=str(a.corpus), training_windows=len(train), held_windows=len(held), signs=n, training_signs=int(len(tr)), held_glyphs_after_the_first=int(he_scored.sum()),
               eligible_held_glyphs=int(eligible.sum()), table_cells_log2=a.bits, note="bits per eligible held glyph; one pass over the training windows on one CPU core", arms={})
    for arm in a.arms:
        extra = dict(FIELD, field_vectors=mixer.neighbour_vectors(tr, n, dim=a.dim)) if arm == "field" else {}
        t0 = time.process_time()
        m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(tr, n)), table, letter=letter, content=mixer.content_signs(counts), page_sign=SEP, **dict(S["model"], bits=a.bits), **extra)
        train_bits = m.read(ids, 0, len(tr))
        t_train = time.process_time() - t0
        out = dict(training_cpu_seconds=round(t_train, 1), training_bits_per_sign_while_learning=round(float(train_bits.mean()), 4))
        for mode, learn in (("frozen", False), ("learning_while_reading", True)):
            r = copy.deepcopy(m)
            t0 = time.process_time()
            bits = r.read(ids, len(tr), len(ids), learn=learn)
            by = {src: round(float(bits[eligible & (he_source == src)].mean()), 4) for src in sorted(set(he_source[eligible]))}
            out[mode] = dict(bits_per_eligible_glyph=round(float(bits[eligible].mean()), 4), by_source=by, cpu_seconds=round(time.process_time() - t0, 1))
            del r
        out["peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
        res["arms"][arm] = out
        print(json.dumps({arm: out}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("eligible held glyphs:", res["eligible_held_glyphs"], "(the recurrent predictor's count: 321,136 of 328,543)")


if __name__ == "__main__":
    main()
