"""Restore a sign pair with optical neighbour counts backed off to dictionary radicals."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json

import numpy as np


def dictionary_radicals(path):
    by_character = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("char") and row.get("radical"):
                by_character[row["char"]].add(row["radical"])
    return {
        ch: next(iter(values))
        for ch, values in by_character.items()
        if len(values) == 1
    }


def permute_radicals(radicals, frequencies):
    buckets = defaultdict(list)
    for label in radicals:
        buckets[frequencies[label].bit_length() - 1].append(label)
    mapping = {}
    for labels in buckets.values():
        labels.sort(
            key=lambda label: sha256(("obimd-radical-v1|" + label).encode()).digest()
        )
        for index, label in enumerate(labels):
            mapping[label] = radicals[labels[(index + 1) % len(labels)]]
    return mapping


def smooth(prior, counts):
    if not counts:
        return prior
    total = sum(counts.values()) + 8
    result = prior * (8 / total)
    for i, count in counts.items():
        result[i] += count / total
    return result


class RadicalCounts:
    def __init__(self, pairs, base, counts, radicals, frequencies):
        self.pairs = tuple(map(tuple, pairs))
        self.base_counts = base
        self.prior = np.asarray(base, dtype=np.float64) / sum(base)
        self.counts = counts
        self.frequencies = frequencies
        self.maps = {
            "identity": {},
            "authentic": radicals,
            "permuted": permute_radicals(radicals, frequencies),
        }
        self.pooled = {}
        for name, mapping in self.maps.items():
            tables = [defaultdict(Counter), defaultdict(Counter)]
            for side, table in enumerate(counts[:2]):
                for (label,), values in table.items():
                    if label in mapping:
                        tables[side][mapping[label]].update(values)
            self.pooled[name] = tables

    @classmethod
    def fit(cls, groups, exemplars, radical_for_char):
        frequency, readings, observed = Counter(), defaultdict(set), Counter()
        contexts = [defaultdict(Counter) for _ in range(3)]
        for group in groups:
            for label, char, bits in zip(
                group.labels, group.readings, group.bits, strict=True
            ):
                if label and bits is not None:
                    frequency[label] += 1
                    if char:
                        readings[label].add(char)
            for i in range(1, len(group.labels) - 2):
                left, first, second, right = group.labels[i - 1 : i + 3]
                if (
                    not left
                    or not right
                    or first not in exemplars
                    or second not in exemplars
                ):
                    continue
                if any(bits is None for bits in group.bits[i - 1 : i + 3]):
                    continue
                pair = (first, second)
                observed[pair] += 1
                for table, key in zip(contexts, ((left,), (right,), (left, right))):
                    table[key][pair] += 1
        if not observed:
            raise ValueError("No eligible training observations")
        pairs = sorted(observed)
        index = {pair: i for i, pair in enumerate(pairs)}
        tables = [
            {k: Counter({index[p]: n for p, n in v.items()}) for k, v in t.items()}
            for t in contexts
        ]
        radicals = {}
        for label, chars in readings.items():
            if len(chars) == 1:
                char = next(iter(chars))
                if char in radical_for_char:
                    radicals[label] = radical_for_char[char]
        return cls(pairs, [observed[p] for p in pairs], tables, radicals, frequency)

    def distribution(self, left, right, grouping):
        sides = []
        for i, label in enumerate((left, right)):
            radical = self.maps[grouping].get(label)
            prior = smooth(self.prior, self.pooled[grouping][i].get(radical))
            sides.append(smooth(prior, self.counts[i].get((label,))))
        return smooth((sides[0] + sides[1]) / 2, self.counts[2].get((left, right)))

    def predict(self, left, right, grouping):
        p = self.distribution(left, right, grouping)
        i = int(np.argmax(p))
        return {"labels": list(self.pairs[i]), "probability": float(p[i])}

    def save(self, path):
        tables = [
            [[key, sorted(values.items())] for key, values in sorted(table.items())]
            for table in self.counts
        ]
        data = [
            self.pairs,
            self.base_counts,
            tables,
            self.maps["authentic"],
            self.frequencies,
        ]
        raw = json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode()
        path.write_bytes(gzip.compress(raw, mtime=0))

    @classmethod
    def load(cls, path):
        pairs, base, tables, radicals, frequencies = json.loads(
            gzip.decompress(path.read_bytes())
        )
        counts = [{tuple(k): Counter(dict(v)) for k, v in t} for t in tables]
        return cls(pairs, base, counts, radicals, frequencies)
