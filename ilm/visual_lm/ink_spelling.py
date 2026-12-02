"""Exact word-copy and glyph-spelling actions on aligned optical word images.

Each word is a nonempty sequence of 32x32 uint8 ink-density cells, in cell-major
order (zero is background). Word/sentence separators belong to the renderer.
Motor addresses identify original bank entries, never reference-buffer bytes.
"""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

CELL_BYTES = 32 * 32
BLANK = bytes(CELL_BYTES)


def cells(word: bytes) -> tuple[bytes, ...]:
    if not isinstance(word, bytes) or not word or len(word) % CELL_BYTES:
        raise ValueError("Expected a nonempty word of complete 32x32 byte cells")
    parts = tuple(word[i:i + CELL_BYTES] for i in range(0, len(word), CELL_BYTES))
    if BLANK in parts:
        raise ValueError("A word cannot contain a blank separator")
    return parts


class InkBank:
    """Index optical assets in input order, keeping the first address for each shape."""

    def __init__(self, words: Iterable[bytes]):
        self.words = tuple(words)
        self.word_index: dict[bytes, int] = {}
        self.glyph_index: dict[bytes, tuple[int, int]] = {}
        for i, word in enumerate(self.words):
            self.word_index.setdefault(word, i)
            for j, shape in enumerate(cells(word)):
                self.glyph_index.setdefault(shape, (i, j))


@dataclass(frozen=True, slots=True)
class Address:
    bank: str
    word: int
    cell: int | None = None  # None copies the whole word in one action.


class InkSpeller:
    """Ordered banks for the two routes. An empty glyph-bank list disables spelling."""

    def __init__(self, word_banks: dict[str, InkBank], glyph_banks: dict[str, InkBank]):
        if any(word_banks[k] is not glyph_banks[k] for k in word_banks.keys() & glyph_banks.keys()):
            raise ValueError("One address label cannot denote two different banks")
        self.word_banks = word_banks.copy()
        self.glyph_banks = glyph_banks.copy()

    def oracle(self, target: bytes) -> tuple[Address, ...] | None:
        """Shortest action path for this supplied word; prefer copying on a one-cell tie."""
        parts = cells(target)
        for k, bank in self.word_banks.items():
            if target in bank.word_index:
                return (Address(k, bank.word_index[target]),)
        path = []
        for part in parts:
            for k, bank in self.glyph_banks.items():
                if part in bank.glyph_index:
                    path.append(Address(k, *bank.glyph_index[part]))
                    break
            else:
                return None
        return tuple(path)

    def emit(self, actions: Sequence[Address]) -> bytes:
        """Resolve one word from allowed motor addresses, without a target argument."""
        if not actions:
            raise ValueError("A word requires at least one action")
        parts = []
        for a in actions:
            bank = (self.word_banks if a.cell is None else self.glyph_banks).get(a.bank)
            if bank is None or not 0 <= a.word < len(bank.words):
                raise ValueError("Ineligible motor bank or word address")
            word = bank.words[a.word]
            if a.cell is None:
                if len(actions) != 1:
                    raise ValueError("Word copying and glyph spelling are alternative routes")
                return word
            if not 0 <= a.cell < len(word) // CELL_BYTES:
                raise ValueError("Invalid motor cell address")
            start = a.cell * CELL_BYTES
            parts.append(word[start:start + CELL_BYTES])
        return b"".join(parts)
