"""A causal byte law and lossless arithmetic code for 32-square grayscale ink."""

from bisect import bisect_right
import math

import numpy as np


SIDE = 32
PIXELS = SIDE * SIDE
TOTAL = 1 << 16
HALF = 1 << 31
QUARTER = HALF // 2
MASK = 2 * HALF - 1
BINS = np.array([0] + [1] * 127 + [2] * 127 + [3], dtype=np.uint8)


def arrays(raw):
    if len(raw) != PIXELS:
        raise ValueError("Expected 1,024 row-major ink bytes")
    pixels = np.frombuffer(raw, dtype=np.uint8)
    grid = np.full((SIDE + 1, SIDE + 1), 4, dtype=np.uint8)
    grid[1:, 1:] = BINS[pixels].reshape(SIDE, SIDE)
    contexts = (5 * grid[1:, :-1] + grid[:-1, 1:]) * 5 + grid[:-1, :-1]
    return contexts.ravel(), pixels


class SpatialInk:
    def __init__(self, frequencies):
        frequencies = np.asarray(frequencies)
        if (
            frequencies.shape != (125, 256)
            or frequencies.dtype.kind not in "iu"
            or np.any(frequencies < 1)
            or not np.all(frequencies.sum(axis=1) == TOTAL)
        ):
            raise ValueError(
                "Expected 125 strictly positive distributions with total 65,536"
            )
        self.frequencies = frequencies.astype(np.int32)
        self.cdf = np.pad(np.cumsum(self.frequencies, axis=1), ((0, 0), (1, 0)))
        self.log2p = np.log2(self.frequencies) - 16

    @classmethod
    def fit(cls, observations, prior):
        prior = np.asarray(prior, dtype=np.float64)
        if (
            prior.shape != (256,)
            or not np.all(prior > 0)
            or not math.isclose(prior.sum(), 1)
        ):
            raise ValueError("Expected a normalized positive intensity prior")
        counts = np.zeros((125, 256), dtype=np.float64)
        for raw, repeats in observations:
            if repeats < 1:
                raise ValueError("Training frequencies must be positive")
            contexts, pixels = arrays(raw)
            np.add.at(counts, (contexts, pixels), repeats)
        counts += 256 * prior
        quotas = (TOTAL - 256) * counts / counts.sum(axis=1, keepdims=True)
        whole = np.floor(quotas).astype(np.int32)
        frequencies = whole + 1
        for row, remaining in enumerate(TOTAL - frequencies.sum(axis=1)):
            order = np.argsort(whole[row] - quotas[row], kind="stable")
            frequencies[row, order[:remaining]] += 1
        return cls(frequencies)

    def log_mass(self, raw):
        contexts, pixels = arrays(raw)
        return float(self.log2p[contexts, pixels].sum())

    def first_ink_log_bound(self):
        contexts, _ = arrays(bytes(PIXELS))
        prefix = 0.0
        best = -math.inf
        for row in contexts:
            best = max(best, prefix + float(self.log2p[row, 1:].max()))
            prefix += float(self.log2p[row, 0])
        return best

    def encode(self, raw):
        contexts, pixels = arrays(raw)
        low, high = 0, MASK
        pending = 0
        bits = bytearray()

        def emit(bit):
            nonlocal pending
            bits.append(bit)
            bits.extend(bytes([1 - bit]) * pending)
            pending = 0

        for context, value in zip(contexts, pixels, strict=True):
            row, symbol = self.cdf[context], int(value)
            width = high - low + 1
            high = low + width * int(row[symbol + 1]) // TOTAL - 1
            low += width * int(row[symbol]) // TOTAL
            while True:
                if high < HALF:
                    emit(0)
                elif low >= HALF:
                    emit(1)
                    low -= HALF
                    high -= HALF
                elif low >= QUARTER and high < 3 * QUARTER:
                    pending += 1
                    low -= QUARTER
                    high -= QUARTER
                else:
                    break
                low *= 2
                high = 2 * high + 1
        pending += 1
        emit(int(low >= QUARTER))
        return np.packbits(np.frombuffer(bits, dtype=np.uint8)).tobytes()

    def decode(self, wire):
        if not wire or len(wire) > (16 * PIXELS + 64) // 8:
            raise ValueError("Invalid tile frame length")
        bits = iter(np.unpackbits(np.frombuffer(wire, dtype=np.uint8)).tolist())
        register = 0
        for _ in range(32):
            register = 2 * register + next(bits, 0)
        low, high = 0, MASK
        grid = np.full((SIDE + 1, SIDE + 1), 4, dtype=np.uint8)
        out = bytearray()
        for i in range(1, SIDE + 1):
            for j in range(1, SIDE + 1):
                context = (5 * int(grid[i, j - 1]) + int(grid[i - 1, j])) * 5 + int(
                    grid[i - 1, j - 1]
                )
                row = self.cdf[context]
                width = high - low + 1
                position = ((register - low + 1) * TOTAL - 1) // width
                symbol = bisect_right(row, position) - 1
                out.append(symbol)
                grid[i, j] = BINS[symbol]
                high = low + width * int(row[symbol + 1]) // TOTAL - 1
                low += width * int(row[symbol]) // TOTAL
                while True:
                    if high < HALF:
                        shift = 0
                    elif low >= HALF:
                        shift = HALF
                    elif low >= QUARTER and high < 3 * QUARTER:
                        shift = QUARTER
                    else:
                        break
                    low = 2 * (low - shift)
                    high = 2 * (high - shift) + 1
                    register = 2 * (register - shift) + next(bits, 0)
        raw = bytes(out)
        if self.encode(raw) != wire:
            raise ValueError("Invalid or noncanonical tile frame")
        return raw
