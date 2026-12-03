"""Exact address aliases of a one-span edit on a page of opaque pictured-word keys."""

from bisect import bisect_right
from collections.abc import Sequence
from itertools import accumulate, chain

FIELDS = ("title", "section", "before", "sentence", "after")


class _Removals(Sequence):
    """Row i contains (i,i), (i,i+1), ..., (i,n)."""

    def __init__(self, n):
        self.n = n
        self.first = tuple(accumulate(range(n + 1, 0, -1), initial=0))

    def __len__(self):
        return self.first[-1]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[k] for k in range(len(self))[index]]
        index = range(len(self))[index]
        i = bisect_right(self.first, index) - 1
        return i, i + index - self.first[i]

    def __iter__(self):
        return ((i, j) for i in range(self.n + 1) for j in range(i, self.n + 1))


def _prefix_lengths(words):
    """Z algorithm: length of the prefix repeated at each subsequent position."""
    lengths = [0] * len(words)
    left = right = 0
    for k in range(1, len(words)):
        if k < right:
            lengths[k] = min(right - k, lengths[k - left])
        while (
            k + lengths[k] < len(words) and words[lengths[k]] == words[k + lengths[k]]
        ):
            lengths[k] += 1
        if k + lengths[k] > right:
            left, right = k, k + lengths[k]
    return lengths


class _Insertions(Sequence):
    """One empty address followed by one row of growing spans per field word."""

    def __init__(self, fields):
        self.blocks = tuple(
            (field, start, len(words) - start)
            for field, words in fields.items()
            for start in range(len(words))
        )
        self.first = tuple(
            accumulate((width for _, _, width in self.blocks), initial=1)
        )
        self.words = tuple(chain.from_iterable(fields.values()))
        self.longest = max(map(len, fields.values()))

    def __len__(self):
        return self.first[-1]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[k] for k in range(len(self))[index]]
        index = range(len(self))[index]
        if index == 0:
            return None, 0, 0
        row = bisect_right(self.first, index) - 1
        field, start, _ = self.blocks[row]
        return field, start, start + 1 + index - self.first[row]

    def __iter__(self):
        yield None, 0, 0
        for field, start, width in self.blocks:
            for length in range(1, width + 1):
                yield field, start, start + length

    def matching_starts(self, pattern, minimum):
        """Yield (ID for length one, longest matching length) in address order."""
        lengths = _prefix_lengths(pattern + self.words)
        for k, (_, _, width) in enumerate(self.blocks):
            # The flattened scan can run beyond either the query or a field edge.
            # Clipping both gives precisely the legal contiguous matches at k.
            longest = min(lengths[len(pattern) + k], len(pattern), width)
            if longest >= minimum:
                yield self.first[k], longest


class SpanEditIndex:
    """Index all source-conditioned removal and insertion actions with linear storage.

    Both address sequences support len, indexing, slicing and iteration. Removal
    IDs order (start,end) lexicographically, including every zero-width gap.
    Insertion ID 0 means (None,0,0). Remaining IDs order nonempty spans by FIELDS,
    start, then end. Repeated content always retains its own source address.
    All offsets index half-open ranges of words.
    """

    def __init__(self, page):
        self._fields = {name: tuple(getattr(page, name)) for name in FIELDS}
        self._source = self._fields["sentence"]
        self.removals = _Removals(len(self._source))
        self.insertions = _Insertions(self._fields)

    def paint(self, removal_id, insertion_id):
        """Apply one address pair, returning original word keys in surface order."""
        i, j = self.removals[removal_id]
        field, start, end = self.insertions[insertion_id]
        inserted = () if field is None else self._fields[field][start:end]
        return self._source[:i] + inserted + self._source[j:]

    def paths(self, target):
        """Yield every exact (removal_id,insertion_id), sorted by the two IDs.

        Let n and t be source and target lengths. For cut [i,j), both retained
        edges must agree. The donor must equal target[i:i+L], with L=t-n+j-i.
        One linear prefix-match scan per eligible i finds all donor starts for
        every legal L. Iteration visits only those starts that can still match.

        With M total field words, P eligible prefix positions and K output pairs,
        time is O(n+t+P*(M+1)+K) and working space is O(n+t+M) including the
        target. No removal-by-insertion matrix or list of painted edits is built.
        """
        target = tuple(target)
        source = self._source
        n, t = len(source), len(target)
        prefix = 0
        while prefix < min(n, t) and source[prefix] == target[prefix]:
            prefix += 1
        suffix = 0
        while suffix < min(n, t) and source[n - suffix - 1] == target[t - suffix - 1]:
            suffix += 1

        delta = t - n
        for i in range(prefix + 1):
            # Since j >= i and n-j <= suffix, L must meet both lower bounds.
            minimum = max(0, delta, t - i - suffix)
            maximum = min(t - i, self.insertions.longest)
            if minimum > maximum:
                continue
            # j-i = L-delta, so this is the removal ID at L=0.
            removal_base = self.removals.first[i] - delta
            if minimum == 0:
                yield removal_base, 0
                minimum = 1
            if minimum > maximum:
                continue
            pattern = target[i : i + maximum]
            active = list(self.insertions.matching_starts(pattern, minimum))
            length = minimum
            while active:
                longer = []
                for first, longest in active:
                    yield removal_base + length, first + length - 1
                    if longest > length:
                        longer.append((first, longest))
                active = longer
                length += 1
