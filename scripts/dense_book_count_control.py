"""Fit a suffix-frequency comparator to the same interior word occurrences as the optical writer."""

from time import monotonic
from zipfile import ZipFile
import numpy as np
from scripts.prepare_causal_book_words import PUB, WORK, old
from scripts.evaluate_causal_book_words import FRESH, load_table
from scripts.evaluate_passage_selector import read_ink
from scripts.evaluate_causal_book_words import ARCHIVE
from scripts.score_passage_selector import bounds

BITS = 17
MASK = (1 << BITS) - 1


def fit():
    words = old.base.read(WORK / "forms.json")
    assert len(words) < 1 << BITS
    valid = np.array([x.isascii() and x.isalpha() and len(x) <= 23 for x in words])
    with np.load(old.WORK / "train.npz") as raw:
        keep = np.load(WORK / "keep.npy")
        src = raw["source"][keep]
        end_y = raw["target"][keep, 0]
        tasks = raw["task"][keep].astype(np.int64)
    r, j = np.nonzero((src[:, :-16] != 0) & valid[src[:, 16:]])
    j += 16
    assert len(r) == old.base.read(PUB / "data.json")["interior"]
    y = np.r_[src[r, j], end_y].astype(np.int64)
    weight = np.ones(len(y), np.int32)
    weight[len(r) :] = 4
    task_bits = np.zeros(len(y), np.int64)
    task_bits[len(r) :] = tasks << 54
    keys = np.zeros_like(y)
    table = {}
    for order in range(4):
        if order:
            pred = np.r_[src[r, j - order], src[:, -order]].astype(np.int64)
            keys |= pred << ((order - 1) * BITS)
        contexts, inv = np.unique(keys | task_bits, return_inverse=True)
        pair = (inv.astype(np.int64) << BITS) | y
        unique, idx = np.unique(pair, return_inverse=True)
        count = np.bincount(idx, weights=weight)
        context = unique >> BITS
        target = unique & MASK
        enough = np.bincount(context, weights=count) >= 3
        # Largest count first, then lowest stable image-cache address for tied continuations.
        sort = np.lexsort((target, -count, context))
        starts = np.r_[True, np.diff(context[sort]) != 0]
        winner = sort[starts]
        assert np.array_equal(context[winner], np.arange(len(contexts)))
        table[order] = contexts[enough], target[winner][enough]
    return table


def choose(table, x, task):
    result = np.full(len(x), -1, np.int64)
    keys = task.astype(np.int64) << 54
    for k, (contexts, target) in table.items():
        if k:
            keys |= x[:, -k].astype(np.int64) << ((k - 1) * BITS)
        ids = np.searchsorted(contexts, keys).clip(0, len(contexts) - 1)
        found = contexts[ids] == keys
        result[found] = target[ids[found]]
    assert (result > 0).all()
    return result


def main():
    start = monotonic()
    table = fit()
    seconds = monotonic() - start
    words = old.base.read(WORK / "forms.json")
    res = {}
    combined = {}
    groups = []
    with ZipFile(ARCHIVE) as z:
        for split in FRESH:
            data = load_table(split)
            src = data["source"].copy()
            task = data["task"]
            within = (src == data["target"][:, 0, None]).any(1)
            flags = []
            density = []
            result = {}
            face = old.base.Ink()
            for j in range(3):
                h = choose(table, src, task)
                gold = read_ink(z, split + f"/gold{j+1}")
                original = read_ink(z, split + f"/dense/word{j+1}")
                ink = [face.array()[ids] for ids in (face.encode(words[k]) for k in h)]
                flags.append(
                    np.array(
                        [np.array_equal(a, b) for a, b in zip(ink, gold, strict=True)]
                    )
                )
                density.append(
                    np.array(
                        [
                            np.array_equal(a, b)
                            for a, b in zip(original, gold, strict=True)
                        ]
                    )
                )
                src = np.column_stack((src[:, 1:], h))
                for name, eligible in [
                    (f"prefix{j+1}", (task == 0) & ~data["ends"][:, :j].any(1))
                ] + (
                    [("all", np.ones(len(h), bool)), ("absent", ~within)]
                    if j == 0
                    else []
                ):
                    ok = np.logical_and.reduce(flags)[eligible]
                    neural = np.logical_and.reduce(density)[eligible]
                    result[name] = dict(
                        n=int(eligible.sum()),
                        correct=int(ok.sum()),
                        dense=int(neural.sum()),
                    )
                    combined.setdefault(name, []).append(
                        (
                            ok,
                            neural,
                            data["group"][eligible] + (0 if split == "fiction" else 48),
                        )
                    )
            res[split] = result
    aggregate = {}
    for name, rows in combined.items():
        local, neural, g = map(np.concatenate, zip(*rows))
        aggregate[name] = dict(
            n=len(g),
            count_correct=int(local.sum()),
            neural_correct=int(neural.sum()),
            difference_ci=bounds(neural, local, g),
        )
    old.base.dump(
        PUB / "dense_counts.json",
        dict(
            training_seconds=seconds,
            ncontexts=[len(v[0]) for v in table.values()],
            archive=old.base.sha(ARCHIVE),
            splits=res,
            combined=aggregate,
        ),
    )
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
