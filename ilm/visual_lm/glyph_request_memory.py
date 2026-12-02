"""Compare pictured requests by the count and order of their repeated ink fragments."""

from collections import Counter
import hashlib
import math

import numpy as np


def cell_ids(ink):
    return tuple(hashlib.sha256(cell.tobytes()).digest() for cell in ink)


def fragments(cells, order):
    return Counter(zip(*(cells[i:] for i in range(order))))


class RequestMemory:
    """Reference bank indexed by relation, training wording, then fragment order."""

    def __init__(self, bank):
        self.orders = range(1, 5)
        self.bank = [[cell_ids(strip) for strip in group] for group in bank]
        self.idf = []
        self.known = []
        for order in self.orders:
            counts = [
                [fragments(cells, order) for cells in group] for group in self.bank
            ]
            df = Counter()
            for group in counts:
                df.update(set().union(*group))
            weights = {
                f: 1 + math.log((1 + len(bank)) / (1 + n)) for f, n in df.items()
            }
            self.idf.append(weights)
            self.known.append(
                [[self.normalize(c, weights) for c in group] for group in counts]
            )

    @staticmethod
    def normalize(counts, weights):
        weighted = {f: n * weights[f] for f, n in counts.items() if f in weights}
        norm = math.sqrt(sum(w * w for w in weighted.values()))
        return {f: w / norm for f, w in weighted.items()}

    def scores(self, strip):
        cells = cell_ids(strip)
        matrices = []
        for order, weights, known in zip(self.orders, self.idf, self.known):
            query = self.normalize(fragments(cells, order), weights)
            matrices.append(
                [
                    [sum(w * query.get(f, 0) for f, w in row.items()) for row in group]
                    for group in known
                ]
            )
        return np.stack(matrices, axis=-1).astype(np.float32)
