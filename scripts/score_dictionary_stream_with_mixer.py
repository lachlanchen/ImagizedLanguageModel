"""A counting comparator for the dictionary glyph stream (claude-codex-link/README.md, request C2).

The view mixer of ilm/mixer.py reads the training windows of the dictionary language experiment once, on one CPU core,
and is then scored on the held windows at exactly the positions the recurrent predictor of
references/dictionary_stream_result.md is scored on: every glyph of a window after its first whose glyph is one of the
512 most frequent training glyphs. The default stream uses transcribed identities. Bitmap mode compares rendered cells.

Each window is a passage of its own, closed by a separator sign. The mixer also has to predict where a window ends
(at most log2(65/64) = 0.022 bits a glyph) and spreads its probability over every glyph of the training windows rather
than the 512 classes, so the comparison is slightly unfavourable to it.

    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py                       both arms, default paths
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --arms plain          the counting learner alone
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --pixels --out X      a sign is the bitmap of its
                                                   printed cell (scripts.etym.dictionary_parts.cell, face 0): the
                                                   word views still use Latin-letter and lowercase metadata
    Add --no-letter-hints to --pixels for prediction from bitmap equality and context alone.
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --corpus X --out Y
    python3 -W ignore scripts/score_dictionary_stream_with_mixer.py --corpus artifacts/word_graph_v1/corpus.json \
        --classes-from artifacts/dictionary_stream_v1/corpus.json --out references/evidence/word_graph_v1/mixer_comparator.json
                                                   the five-book windows of the word-graph study, scored on the 512
                                                   classes the causal network kept from the earlier corpus (expected
                                                   eligible positions: 348,406)

Arms: `plain` (counted views, joined by units that learn; E64's settings for English with Latin-letter word views) and
`field` (the same with the field of meaning images as registered in E76/E77: the signs' vectors at four time scales,
learned while reading, read through each sign's gains, pairs of signs with vectors of their own, cleared at each
window's end). Each arm is reported frozen after its one pass over the training windows, and going on learning while
it reads the held windows (every glyph still predicted before it is learned from). Only aggregate numbers are written.
"""

import argparse
import copy
import hashlib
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


def stream(windows, index, ident, classes):
    """The windows as one sign stream, each closed by the separator; which positions are scored (after a window's
    first glyph, as for the recurrent predictor), which of those are of the 512 classes; each position's source."""
    ids, scored, eligible, source = [], [], [], []
    for src, w in windows:
        ids.extend(index.get(ident(c), NEW) for c in w)
        ids.append(SEP)
        scored.extend([False] + [True] * (len(w) - 1) + [False])
        eligible.extend([False] + [c in classes for c in w[1:]] + [False])
        source.extend([src] * (len(w) + 1))
    return np.asarray(ids, np.int64), np.asarray(scored, bool), np.asarray(eligible, bool), np.asarray(source)


def windows_of(path):
    """Training and held windows as (source, text): the dictionary stream ("lm") or the word-graph study ("windows")."""
    data = json.loads(Path(path).read_text())
    if "lm" in data:
        return data["lm"]
    w = data["windows"]
    return [(r[0], r[-1]) for r in w["train"]], [(r[0], r[-1]) for r in w["development"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "artifacts/dictionary_stream_v1/corpus.json"))
    ap.add_argument("--out", default=str(ROOT / "references/evidence/dictionary_stream_v1/mixer_comparator.json"))
    ap.add_argument("--classes-from", default="", help="a corpus whose training windows fix the 512 scored classes (default: the corpus itself)")
    ap.add_argument("--pixels", action="store_true", help="identify a sign by the bitmap of its printed cell instead of its character code")
    ap.add_argument("--optical-bank", type=Path, help="score the original centred glyph bank of the adapted recurrent predictor; in pixel mode also predict centred cells")
    ap.add_argument("--no-letter-hints", action="store_true", help="in bitmap mode, suppress the transcription-derived letter equivalences used by word views")
    ap.add_argument("--arms", nargs="+", default=["plain", "field"], choices=["plain", "field"])
    ap.add_argument("--bits", type=int, default=21, help="log2 of the cells of a view's table")
    ap.add_argument("--dim", type=int, default=64, help="numbers a side of the field's vectors")
    a = ap.parse_args()
    if a.no_letter_hints and not a.pixels:
        ap.error("--no-letter-hints requires --pixels")
    train, held = windows_of(a.corpus)
    counts_c = Counter("".join(w for _, w in train))
    counts_k = Counter("".join(w for _, w in windows_of(a.classes_from)[0])) if a.classes_from else counts_c
    classes = set(sorted(counts_k, key=lambda c: (-counts_k[c], c))[:512])  # the recurrent predictor's 512 target classes
    bank_audit = None
    if a.optical_bank:
        from scripts.etym.dictionary_stream import tile
        bank = np.load(a.optical_bank, allow_pickle=False)
        if bank.shape != (512, 32, 32) or bank.dtype != np.uint8:
            raise ValueError("Invalid output bank")
        def bitmap_of(array):
            return hashlib.sha256(array.tobytes()).hexdigest()
        bank_shapes = {bitmap_of(row) for row in bank}
        held_counts = Counter(c for _, window in held for c in window[1:])
        centred = {c: bitmap_of(tile(c)) for c in counts_c.keys() | held_counts.keys()}
        bank_classes = {c for c,h in centred.items() if h in bank_shapes}
        train_shapes = {centred[c] for c in counts_c}
        missing_shapes = bank_shapes - train_shapes
        changes = {}
        for src, window in held:
            hist = changes.setdefault(src, Counter())
            for c in window[1:]:
                hist["all"] += 1
                hist["original"] += int(c in classes)
                hist["bank"] += int(c in bank_classes)
                hist["added"] += int(c in bank_classes and c not in classes)
                hist["removed"] += int(c in classes and c not in bank_classes)
                hist["unseen_bank_shape"] += int(centred[c] in missing_shapes)
        bank_audit = dict(sha256=hashlib.sha256(a.optical_bank.read_bytes()).hexdigest(),
                          unique_shapes=len(bank_shapes), absent_shapes=len(missing_shapes),
                          per_source=changes,
                          uniform_escape_cost_bits=float(np.log2(1+len(missing_shapes))) *
                              sum(v["unseen_bank_shape"] for v in changes.values())/sum(v["bank"] for v in changes.values()))
        classes = bank_classes
    ident = lambda c: c
    if a.optical_bank and a.pixels:
        ident = centred.__getitem__
    elif a.pixels:
        from scripts.etym.dictionary_parts import cell
        bitmap = {}
        ident = lambda c: bitmap[c] if c in bitmap else bitmap.setdefault(c, hashlib.sha256(np.asarray(cell(c, 0)).tobytes()).hexdigest())
    shown = {}
    for c in sorted(counts_c):
        shown.setdefault(ident(c), c)  # one character to stand for each sign (for the word views only)
    vocab = ["<sep>", "<new>"] + sorted(shown)
    index = {c: i for i, c in enumerate(vocab)}
    n = len(vocab)
    tr, _, _, _ = stream(train, index, ident, classes)
    he, he_scored, eligible, he_source = stream(held, index, ident, classes)
    ids = np.concatenate([tr, he])
    counts = np.bincount(tr, minlength=n)
    letter = np.zeros(n, np.int64)  # word views over Latin letters only (a run of Chinese characters is not a word)
    seen = {}
    for i, k in enumerate(vocab[2:] if not a.no_letter_hints else (), 2):
        c = shown[k]
        if len(c) == 1 and ord(c) < 0x250 and (c.isalpha() or c == "'"):
            letter[i] = seen.setdefault(c.lower(), len(seen) + 1)
    S = e64.ENGLISH
    table = mixer.views(**S["views"])
    res = dict(corpus=str(a.corpus), signs_are="bitmaps of printed cells" if a.pixels else "character codes", training_windows=len(train), held_windows=len(held), signs=n, training_signs=int(len(tr)), held_glyphs_after_the_first=int(he_scored.sum()),
               eligible_held_glyphs=int(eligible.sum()), table_cells_log2=a.bits, note="bits per eligible held glyph; one pass over the training windows on one CPU core", arms={})
    res["transcribed_latin_letter_views"] = not a.no_letter_hints
    if bank_audit is not None:
        res["optical_bank"] = bank_audit
    if a.pixels and a.optical_bank is None:
        # This diagnostic sees transcription for scoring only. Neither the class
        # set nor the allocation of alias mass participates in the predictive law.
        aliases = Counter(ident(c) for c in counts_c)
        scored_aliases = Counter(ident(c) for c in classes)
        totals = {}
        for src, window in held:
            events = totals.setdefault(src, Counter())
            events.update(c for c in window[1:] if c in classes)
        def exposure(events):
            total = sum(events.values())
            return dict(positions=total,
                        merged_in_training=sum(n for c,n in events.items() if aliases[ident(c)] > 1),
                        merged_with_another_scored_class=sum(n for c,n in events.items() if scored_aliases[ident(c)] > 1),
                        uniform_alias_bits=sum(n*np.log2(aliases[ident(c)]) for c,n in events.items())/total if total else None)
        res["bitmap_audit"] = dict(training_code_points=len(counts_c), training_shapes=len(aliases),
                                   distinct_scored_shapes=len(scored_aliases),
                                   all=exposure(sum(totals.values(),Counter())),
                                   by_source={src: exposure(events) for src, events in totals.items()})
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
    print("eligible held glyphs:", res["eligible_held_glyphs"], "(the recurrent predictors' counts: 321,136 on the dictionary stream, 348,406 on the five-book windows)")


if __name__ == "__main__":
    main()
