"""Count HMM for subject and finite anchors in clauses of native word images."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


CELL = 1024


def _states(row):
    tags = row["upos"]
    subject, finite = row["subject"], row["finite"]
    if (
        len(tags) != len(row["w"])
        or not 0 <= subject < len(tags)
        or not 0 <= finite < len(tags)
    ):
        raise ValueError("Expected one tag per word and two in-range anchor positions")
    for i, tag in enumerate(tags):
        yield tag, int(i == subject) | (int(i == finite) << 1)


def _smoothed(counts, pseudocount):
    weights = counts + pseudocount
    return weights / weights.sum(axis=-1, keepdims=True)


class FiniteSubject:
    def __init__(self, lexicon, suffixes, tags, flags, transitions, emissions):
        self._lexicon, self._suffixes = lexicon, suffixes
        self._tags, self._flags = tags, flags
        self._transitions, self._emissions = transitions, emissions
        # Last row is BOS, last column is EOS. Pool raw counts before smoothing.
        self._ordered = _smoothed(transitions, 0.25)
        pooled = _smoothed(transitions.sum(axis=0), 0.25)
        self._pooled = np.broadcast_to(pooled, transitions.shape)
        self._likelihood = _smoothed(emissions, 0.1)

        # Flat destination (seen flags OR current flags, current hidden state).
        n = len(flags)
        masks = np.arange(4)[:, None] | flags
        self._destinations = (masks * n + np.arange(n)).ravel()

    @classmethod
    def fit(cls, rows, words, tiles):
        """Fit both transition laws from zero-based word, cell and anchor indices."""
        states, uses = set(), Counter()
        for row in rows:
            states.update(_states(row))
            uses.update(row["w"])
        if not states or any(len(tile) != CELL for tile in tiles):
            raise ValueError("Expected labelled words and 1024-byte native cells")

        # Count optical identities even if two local IDs denote identical ink.
        keys, frequency = {}, Counter()
        for word_id, count in uses.items():
            if not 0 <= word_id < len(words):
                raise ValueError("Word index outside dictionary")
            cells = words[word_id]
            if len(cells) == 0 or any(not 0 <= i < len(tiles) for i in cells):
                raise ValueError("Expected a nonempty word of local cell indices")
            image = b"".join(tiles[i] for i in cells)
            whole = sha256(image).digest()
            keys[word_id] = whole, sha256(image[-2 * CELL :]).digest()
            frequency[whole] += count

        frequent = (key for key, count in frequency.items() if count >= 3)
        lexicon = {key: i for i, key in enumerate(frequent)}
        suffixes, symbols = {}, {}
        for word_id, (whole, suffix) in keys.items():
            if whole in lexicon:
                symbols[word_id] = lexicon[whole]
            else:
                symbols[word_id] = suffixes.setdefault(
                    suffix, len(lexicon) + len(suffixes)
                )

        states = sorted(states)
        index = {state: i for i, state in enumerate(states)}
        n = len(states)
        transitions = np.zeros((n + 1, n + 1), dtype=np.int64)
        emissions = np.zeros((n, len(lexicon) + len(suffixes) + 1), dtype=np.int64)
        for row in rows:
            previous = n
            for word_id, state in zip(row["w"], _states(row)):
                current = index[state]
                transitions[previous, current] += 1
                emissions[current, symbols[word_id]] += 1
                previous = current
            transitions[previous, n] += 1

        tags, flags = zip(*states)
        return cls(
            lexicon, suffixes, np.array(tags), np.array(flags), transitions, emissions
        )

    def _symbol(self, image):
        if len(image) == 0 or len(image) % CELL:
            raise ValueError("Expected a complete word of 1024-byte native cells")
        symbol = self._lexicon.get(sha256(image).digest())
        if symbol is None:
            suffix = sha256(image[-2 * CELL :]).digest()
            symbol = self._suffixes.get(suffix, self._emissions.shape[1] - 1)
        return symbol

    def posterior(self, clause: list[bytes], ordered: bool) -> float:
        """Return P(seen subject and finite | word images, EOS), before score flooring."""
        law = self._ordered if ordered else self._pooled
        n = len(self._flags)
        mass = np.zeros((4, n + 1))
        mass[0, n] = 1.0  # Start at BOS with neither flag.
        symbols = map(self._symbol, clause)
        if not ordered:
            # Equal multisets must tie even under floating-point accumulation.
            symbols = sorted(symbols)
        for symbol in symbols:
            # Unoptimized einsum uses NumPy's serial contraction, independent of BLAS.
            incoming = np.einsum("mi,ij->mj", mass, law[:, :n], optimize=False)
            incoming *= self._likelihood[:, symbol]
            updated = np.bincount(self._destinations, incoming.ravel(), minlength=4 * n)
            mass[:, :n] = updated.reshape(4, n) / updated.sum()
            mass[0, n] = 0.0
        ended = (mass * law[:, n]).sum(axis=1)
        return float(ended[3] / ended.sum())

    def save(self, path):
        """Atomically save the count tables, state labels and optical class digests."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / "model.npz"
            np.savez_compressed(
                temporary,
                lexicon=np.array(list(self._lexicon), dtype="V32"),
                suffixes=np.array(list(self._suffixes), dtype="V32"),
                tags=self._tags,
                flags=self._flags,
                transitions=self._transitions,
                emissions=self._emissions,
            )
            temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            lexicon = {key: i for i, key in enumerate(data["lexicon"].tolist())}
            suffixes = {
                key: i for i, key in enumerate(data["suffixes"].tolist(), len(lexicon))
            }
            return cls(
                lexicon,
                suffixes,
                data["tags"],
                data["flags"],
                data["transitions"],
                data["emissions"],
            )
