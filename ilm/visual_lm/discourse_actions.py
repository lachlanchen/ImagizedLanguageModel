"""Native word surfaces and the eight anchored edits of the discourse writer.

Corpus addresses compare ink or retrieve an image. Learned weights use only optical
features, the frozen atlas position, and a position within the current source.
"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

SIZE = 32
KEEP, CASE, DROP_LEFT, DROP_RIGHT, PERIOD, COMMA, QUOTE_LEFT, QUOTE_RIGHT = range(8)
BREAK, STOP, PAD, BEGIN = -2, -1, -3, -4
OPS = 8


class Edits:
    def __init__(self, marks, case, period, comma, quote):
        self.marks = frozenset(marks)
        self.case = dict(case)
        self.period, self.comma, self.quote = period, comma, quote

    def variants(self, word):
        """All eight outcomes in fixed order. An unavailable edit retains the ink."""
        if not word:
            raise ValueError("A word must have ink")
        first, last = word[0], word[-1]
        left = word[1:] if len(word) > 1 and first in self.marks else word
        right = word[:-1] if len(word) > 1 and last in self.marks else word
        return (word, (self.case.get(first, first),) + word[1:], left, right,
                word + (self.period,), word + (self.comma,),
                (self.quote,) + word, word + (self.quote,))

    @classmethod
    def from_ids(cls, glyph, known, bank_glyphs):
        """Compile the fixed motor grammar once from visible glyphs in the dataset.

        glyph maps a character to its native byte image. known maps byte images to
        stable local glyph IDs. The Unicode categories define offline edit operators.
        """
        import unicodedata
        marks = set()
        def read(c):
            try:
                return known.get(glyph(c))
            except ValueError as err:
                if "No installed font contains" not in str(err):
                    raise
                return None
        with_categories = (chr(i) for i in range(0x110000))
        for c in with_categories:
            if unicodedata.category(c).startswith("P"):
                g = read(c)
                if g is not None:
                    marks.add(g)
        case = {}
        for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
            a, b = read(c), read(c.swapcase())
            if a is not None and b in bank_glyphs:
                case[a] = b
        punctuation = [read(c) for c in '.,"']
        if any(x not in bank_glyphs for x in punctuation):
            raise ValueError("Required punctuation absent from the frozen atlas")
        return cls(marks, case, *punctuation)

    def as_dict(self):
        return dict(marks=sorted(self.marks), case=sorted(self.case.items()),
                    period=self.period, comma=self.comma, quote=self.quote)


class WordImages:
    """Lookup optical features and emit actual source or atlas pixels at inference."""
    def __init__(self, directory):
        directory = Path(directory)
        self.tiles = list(np.load(directory / "glyphs.npy", mmap_mode="r"))
        self.tile_ids = {g.tobytes(): i for i, g in enumerate(self.tiles)}
        if len(self.tile_ids) != len(self.tiles):
            raise ValueError("Duplicate glyph images")
        with (directory / "words.jsonl").open() as rows:
            self.words = [tuple(json.loads(row)) for row in rows]
        self.word_ids = {s: i for i, s in enumerate(self.words)}
        if len(self.word_ids) != len(self.words):
            raise ValueError("Duplicate word surfaces")
        self.base_features = np.load(directory / "features.npy", mmap_mode="r")
        self.bank_ids = np.load(directory / "bank_ids.npy").tolist()
        if self.base_features.shape != (len(self.words), 200) or len(self.bank_ids) != 3428:
            raise ValueError("Invalid image feature table or frozen atlas")
        self.edits = Edits(**json.loads((directory / "edits.json").read_text()))
        self._finish()

    def _finish(self):
        from ilm.visual_lm.natural_reason import shape
        self.extra_feature = lru_cache(maxsize=4096)(lambda i: shape(self.word_ink(i)))
        self.variants = lru_cache(maxsize=131072)(self._variants)
        self.bank_routes = defaultdict(list)
        for anchor, w in enumerate(self.bank_ids):
            for op, dest in enumerate(self.variants(w)):
                self.bank_routes[dest].append((anchor, op))

    def export_motors(self, path):
        """Export the optical grammar and the 3,428 bank words, independent of corpus rows."""
        from io import BytesIO
        from zipfile import ZIP_DEFLATED, ZipFile
        buffer = BytesIO()
        np.save(buffer, np.asarray(self.tiles, dtype=np.uint8), allow_pickle=False)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("glyphs.npy", buffer.getvalue())
            archive.writestr("bank.json", json.dumps([self.words[i] for i in self.bank_ids]))
            archive.writestr("edits.json", json.dumps(self.edits.as_dict()))

    @classmethod
    def from_motors(cls, path):
        from io import BytesIO
        from zipfile import ZipFile
        from ilm.visual_lm.natural_reason import shape
        self = cls.__new__(cls)
        with ZipFile(path) as archive:
            tiles = np.load(BytesIO(archive.read("glyphs.npy")), allow_pickle=False)
            if tiles.dtype != np.uint8 or tiles.shape[1:] != (SIZE, SIZE):
                raise ValueError("Malformed native glyph palette")
            self.tiles = list(tiles)
            self.words = [tuple(w) for w in json.loads(archive.read("bank.json"))]
            self.edits = Edits(**json.loads(archive.read("edits.json")))
        self.tile_ids = {g.tobytes(): i for i, g in enumerate(self.tiles)}
        self.word_ids = {w:i for i, w in enumerate(self.words)}
        if len(self.words) != 3428 or len(self.word_ids) != 3428:
            raise ValueError("Invalid frozen optical bank")
        self.bank_ids = list(range(len(self.words)))
        self.base_features = np.stack([shape(self.word_ink(i)) for i in self.bank_ids])
        self._finish()
        return self

    def intern(self, cells):
        idx = self.word_ids.get(cells)
        if idx is None:
            idx = len(self.words)
            self.words.append(cells)
            self.word_ids[cells] = idx
        return idx

    def _variants(self, idx):
        return tuple(self.intern(cells) for cells in self.edits.variants(self.words[idx]))

    def emit(self, idx, op):
        return self.variants(idx)[op]

    def read_word(self, ink):
        if not ink or len(ink) % SIZE**2:
            raise ValueError("A word must contain complete 32-pixel cells")
        result = []
        for i in range(0, len(ink), SIZE**2):
            tile = ink[i:i+SIZE**2]
            if not any(tile):
                raise ValueError("Unexpected blank cell inside a word")
            address = self.tile_ids.get(tile)
            if address is None:
                address = len(self.tiles)
                self.tiles.append(np.frombuffer(tile, dtype=np.uint8).reshape(SIZE, SIZE))
                self.tile_ids[tile] = address
            result.append(address)
        return self.intern(tuple(result))

    def word_ink(self, idx):
        return b"".join(self.tiles[i].tobytes() for i in self.words[idx])

    def features_for(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if not ids.size:
            return np.zeros((*ids.shape, 200), dtype=np.float32)
        known = (ids >= 0) & (ids < len(self.base_features))
        features = self.base_features[np.where(known, ids, 0)]
        features[ids < 0] = 0
        for idx in np.unique(ids[~known & (ids >= 0)]):
            features[ids == idx] = self.extra_feature(int(idx))
        return features


def batch_for(index, examples, device="cpu"):
    """Marginalization paths depend on source pixels and target surfaces only."""
    import torch
    sources, targets = [], []
    for src, groups in examples:
        if not src or len(groups) != 2 or not all(groups):
            raise ValueError("Expected a source and two nonempty target sentences")
        sources.append(src)
        targets.append([*groups[0], BREAK, *groups[1], STOP])
    def padded(rows):
        arr = np.full((len(rows), max(map(len, rows))), PAD, np.int64)
        for i, row in enumerate(rows):
            arr[i, :len(row)] = row
        return arr
    src_ids, target_ids = padded(sources), padded(targets)
    history = np.full_like(target_ids, BEGIN)
    history[:, 1:] = target_ids[:, :-1]
    bank_matches, source_matches = [], []
    for i, (src, target) in enumerate(zip(sources, targets, strict=True)):
        source = defaultdict(list)
        for pos, w in enumerate(src):
            for op, dest in enumerate(index.variants(w)):
                source[dest].append((pos, op))
        for t, word in enumerate(target):
            if word < 0:
                continue
            via_src = source.get(word, ())
            via_bank = index.bank_routes.get(word, ())
            if not via_src and not via_bank:
                raise ValueError(f"Unreachable target at batch row {i}, position {t}")
            source_matches.extend((i, t, p, op) for p, op in via_src)
            bank_matches.extend((i, t, p, op) for p, op in via_bank)
    def tensor(value):
        return torch.from_numpy(value).to(device)
    def sparse(matches):
        return tensor(np.asarray(matches, dtype=np.int64).reshape(-1, 4))
    return dict(src=tensor(src_ids), targets=tensor(target_ids), history_ids=tensor(history),
                src_features=tensor(index.features_for(src_ids)),
                history_features=tensor(index.features_for(history)),
                src_match=sparse(source_matches), bank_match=sparse(bank_matches))
