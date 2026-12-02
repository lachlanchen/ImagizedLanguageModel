"""Induce whole-source, two-clause rules from aligned native word-image IDs.

Literal IDs are opaque integers (including zero and negative IDs). A variable is
numbered by its position among source variables and copies one nonempty span.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True, slots=True)
class Variable:
    number: int


Pattern = tuple[int | Variable, ...]
Words = tuple[int, ...]


def _positions(words):
    positions = defaultdict(list)
    for i, word in enumerate(words):
        positions[word].append(i)
    return positions


def _align(source, positions, target):
    """Return source intervals and unmatched literals for one target clause."""
    segments = []
    at = 0
    while at < len(target):
        best_start, best_length = 0, 0
        for start in positions.get(target[at], ()):
            limit = min(len(source) - start, len(target) - at)
            if limit <= best_length:
                continue
            length = 1
            while length < limit and source[start + length] == target[at + length]:
                length += 1
            if length > best_length:
                best_start, best_length = start, length
                if length == len(target) - at:
                    break
        if best_length:
            segments.append((best_start, best_start + best_length))
            at += best_length
        else:
            segments.append(target[at])
            at += 1
    return segments


def _adjacent_variables(pattern):
    return any(isinstance(a, Variable) and isinstance(b, Variable) for a, b in zip(pattern, pattern[1:]))


def _derive(source, targets, frequent):
    positions = _positions(source)
    aligned = [_align(source, positions, group) for group in targets]
    cuts = {0, len(source)}
    used = bytearray(len(source))
    for group in aligned:
        for segment in group:
            if isinstance(segment, tuple):
                left, right = segment
                cuts.update(segment)
                used[left:right] = bytes([1]) * (right - left)

    pattern, binding = [], []
    offsets = {0: 0}
    boundaries = sorted(cuts)
    for left, right in zip(boundaries, boundaries[1:]):
        if not used[left]:
            pattern.extend(source[left:right])
        else:
            start, end = left, right
            if source[start] in frequent:
                pattern.append(source[start])
                start += 1
            if start < end and source[end - 1] in frequent:
                end -= 1
            if start < end:
                pattern.append(Variable(len(binding)))
                binding.append(source[start:end])
            pattern.extend(source[end:right])
        offsets[right] = len(pattern)

    if not binding or len(pattern) == len(binding) or _adjacent_variables(pattern):
        return None
    groups = []
    for segments in aligned:
        group = []
        for segment in segments:
            if isinstance(segment, tuple):
                left, right = segment
                group.extend(pattern[offsets[left] : offsets[right]])
            else:
                group.append(segment)
        if _adjacent_variables(group):
            return None
        groups.append(tuple(group))

    # Realize the induced rule under the very same unique parse used at inference.
    blocks = _literal_blocks(pattern)
    actual = _unique_binding(blocks, source, positions)
    groups = tuple(groups)
    if actual != tuple(binding) or _render(groups, actual) != targets:
        return None
    return (tuple(pattern), groups), tuple(map(len, actual))


def _literal_blocks(pattern):
    """The k variables are the gaps between k+1 blocks. Only the ends may be empty."""
    blocks = [[]]
    for term in pattern:
        if isinstance(term, Variable):
            blocks.append([])
        else:
            blocks[-1].append(term)
    return tuple(tuple(b) for b in blocks)


def _find_block(source, positions, block, first, last):
    """First start of the nonempty block in the inclusive interval [first, last]."""
    matches = positions.get(block[0], ())
    i = bisect_left(matches, first)
    while i < len(matches) and matches[i] <= last:
        start = matches[i]
        if source[start : start + len(block)] == block:
            return start
        i += 1
    return None


def _unique_binding(blocks, source, positions):
    prefix, suffix = blocks[0], blocks[-1]
    tail = len(source) - len(suffix)
    if source[: len(prefix)] != prefix or source[tail:] != suffix:
        return None
    starts = [0]
    cursor = len(prefix)
    for block in blocks[1:-1]:
        start = _find_block(source, positions, block, cursor + 1, tail - len(block) - 1)
        if start is None:
            return None
        starts.append(start)
        cursor = start + len(block)
    if cursor >= tail:
        return None
    starts.append(tail)

    # The greedy starts are componentwise earliest. In any other parse its
    # rightmost displaced block can move right with both greedy neighbors fixed.
    for i in range(1, len(blocks) - 1):
        block = blocks[i]
        if _find_block(source, positions, block, starts[i] + 1, starts[i + 1] - len(block) - 1) is not None:
            return None
    return tuple(source[start + len(block) : end] for start, block, end in zip(starts, blocks, starts[1:]))


def _render(groups, binding):
    output = []
    for group in groups:
        words = []
        for term in group:
            if isinstance(term, Variable):
                words.extend(binding[term.number])
            else:
                words.append(term)
        output.append(tuple(words))
    return tuple(output)


@dataclass(frozen=True, slots=True)
class Rule:
    source: Pattern
    groups: tuple[Pattern, Pattern]
    support: int
    widths: frozenset[tuple[int, ...]]
    first_seen: int


class SpanGrammar:
    """Rule IDs index `rules` in descending priority. No corpus lookup is required."""

    def __init__(self, rules):
        def rank(rule):
            literals = sum(isinstance(term, int) for term in rule.source)
            return -rule.support, -literals, rule.first_seen

        self.rules = tuple(sorted(rules, key=rank))
        self._blocks = tuple(_literal_blocks(r.source) for r in self.rules)
        # A rule must contain its least common source literal. This index only
        # removes impossible candidates; it never changes their selection order.
        literals = [set(t for t in rule.source if isinstance(t, int)) for rule in self.rules]
        frequency = Counter(w for words in literals for w in words)
        self._by_literal = defaultdict(list)
        for rule_id, words in enumerate(literals):
            anchor = min(words, key=lambda w: (frequency[w], w))
            self._by_literal[anchor].append(rule_id)

    @classmethod
    def fit(cls, examples, frequent=None):
        """Fit original (source, [clause1, clause2]) views; optional frequent IDs override the top 96."""
        rows = []
        counts = Counter()
        for source, groups in examples:
            source = tuple(map(index, source))
            groups = tuple(tuple(map(index, group)) for group in groups)
            if not source or len(groups) != 2 or not all(groups):
                raise ValueError("Expected a nonempty source and two nonempty target clauses")
            rows.append((source, groups))
            if frequent is None:
                counts.update(source)
        anchors = {w for w, _ in counts.most_common(96)} if frequent is None else set(map(index, frequent))

        # Key by the entire synchronous rule. Repeated views of one pictured
        # source can never raise support or transfer support between output plans.
        evidence = {}
        for encounter, (source, groups) in enumerate(rows):
            derived = _derive(source, groups, anchors)
            if derived is None:
                continue
            key, lengths = derived
            if key not in evidence:
                evidence[key] = (encounter, set(), set())
            _, sources, widths = evidence[key]
            sources.add(source)
            widths.add(lengths)
        return cls(
            Rule(pattern, groups, len(sources), frozenset(widths), first)
            for (pattern, groups), (first, sources, widths) in evidence.items()
            if len(sources) >= 2
        )

    def write(self, source, arm):
        """Return (two generated clauses, rule ID), or ([source], None) for a literal reading."""
        if arm not in ("flexible", "fixed", "reader"):
            raise ValueError("Unknown span grammar arm")
        source = tuple(map(index, source))
        if arm != "reader":
            positions = _positions(source)
            candidates = sorted(i for w in positions for i in self._by_literal.get(w, ()))
            for rule_id in candidates:
                rule = self.rules[rule_id]
                binding = _unique_binding(self._blocks[rule_id], source, positions)
                if binding is None:
                    continue
                if arm == "fixed" and tuple(map(len, binding)) not in rule.widths:
                    continue
                return [list(words) for words in _render(rule.groups, binding)], rule_id
        return [list(source)], None

    def literal_ids(self):
        """Return the native IDs whose ink must accompany this grammar for deployment."""
        return {
            term
            for rule in self.rules
            for pattern in (rule.source, *rule.groups)
            for term in pattern
            if isinstance(term, int)
        }

    def save(self, path):
        """Atomically write a standalone JSON file. A one-item array denotes a variable."""

        def encode(pattern):
            return [[v.number] if isinstance(v, Variable) else v for v in pattern]

        rules = [
            dict(
                source=encode(r.source),
                groups=[encode(g) for g in r.groups],
                support=r.support,
                widths=sorted(r.widths),
                first_seen=r.first_seen,
            )
            for r in self.rules
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
            temp = Path(stream.name)
            try:
                json.dump({"version": 1, "rules": rules}, stream, separators=(",", ":"))
                stream.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Restore native literals, substitution plans, support and observed width tuples."""
        packet = json.loads(Path(path).read_bytes())
        if packet["version"] != 1:
            raise ValueError("Unknown span grammar version")

        def integer(value):
            return isinstance(value, int) and not isinstance(value, bool)

        def decode(pattern):
            terms = []
            for atom in pattern:
                if isinstance(atom, list) and len(atom) == 1 and integer(atom[0]):
                    terms.append(Variable(atom[0]))
                elif integer(atom):
                    terms.append(atom)
                else:
                    raise ValueError("Invalid grammar atom")
            return tuple(terms)

        rules = []
        for row in packet["rules"]:
            source = decode(row["source"])
            groups = tuple(decode(group) for group in row["groups"])
            variables = [t.number for t in source if isinstance(t, Variable)]
            copied = {t.number for group in groups for t in group if isinstance(t, Variable)}
            widths = frozenset(tuple(w) for w in row["widths"])
            if not (
                0 < len(variables) < len(source)
                and variables == list(range(len(variables)))
                and copied == set(variables)
                and len(groups) == 2
                and all(groups)
                and not any(_adjacent_variables(p) for p in (source, *groups))
                and integer(row["first_seen"])
                and row["first_seen"] >= 0
                and integer(row["support"])
                and row["support"] >= 2
                and 0 < len(widths) <= row["support"]
                and all(len(w) == len(variables) and all(integer(n) and n > 0 for n in w) for w in widths)
            ):
                raise ValueError("Invalid span grammar rule")
            rules.append(Rule(source, groups, row["support"], widths, row["first_seen"]))
        return cls(rules)
