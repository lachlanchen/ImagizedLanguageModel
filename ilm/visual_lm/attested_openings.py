"""Empirical opening edits on depicted word runs. The rest of each clause is copied."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import gzip
import json
from pathlib import Path

CELL_BYTES = 32 * 32
CHECKPOINT = "openings.json.gz"


@dataclass(frozen=True, order=True)
class Edit:
    # 0 = literal prefix, 1 = copy head, 2 = copy head with learned initial capital.
    pointer: int = 0
    prefix: tuple[bytes, ...] = ()
    lower: bool = False


KEEP = Edit()


def recase(word, mapping):
    return mapping.get(word[:CELL_BYTES], word[:CELL_BYTES]) + word[CELL_BYTES:]


def keys(words):
    # The first word is the shared opening. Context may add one or two word images.
    ids = tuple(sha256(w).digest() for w in words[:3])
    return [b"".join(ids[:i]) for i in range(1, len(ids) + 1)]


class OpeningWriter:
    def __init__(self, model_dir):
        with gzip.open(Path(model_dir) / CHECKPOINT, "rt", encoding="ascii") as f:
            packet = json.load(f)
        if packet["version"] != 1:
            raise ValueError("Unknown opening checkpoint version")
        self.stops, self.closers = [
            set(map(bytes.fromhex, packet[k])) for k in ("stops", "closers")
        ]
        self.upper, self.lower = [
            {bytes.fromhex(k): bytes.fromhex(v) for k, v in packet[s]}
            for s in ("upper", "lower")
        ]
        actions = [
            Edit(ptr, tuple(bytes.fromhex(w) for w in prefix), lower)
            for ptr, prefix, lower in packet["actions"]
        ]
        self.tables = {
            bytes.fromhex(k): Counter({actions[i]: n for i, n in counts})
            for k, counts in packet["counts"]
        }

    def group(self, words):
        groups, current = [], []
        for w in words:
            if not isinstance(w, bytes) or not w or len(w) % CELL_BYTES:
                raise ValueError(
                    "Expected nonempty optical word runs with 32 by 32 glyphs"
                )
            current.append(w)
            end = len(w)
            while end and w[end - CELL_BYTES : end] in self.closers:
                end -= CELL_BYTES
            if end and w[end - CELL_BYTES : end] in self.stops:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        return groups

    def answer(self, head: list[bytes], selected: list[bytes], arm: str):
        if arm not in ("context", "pooled"):
            raise ValueError("Expected context or pooled arm")
        groups, trace = [], []
        for words in self.group(selected):
            matches = keys(words)
            if arm == "pooled":
                matches = matches[:1]
            chosen, depth, support = KEEP, 0, 0
            for key in reversed(matches):
                if counts := self.tables.get(key):
                    # Identity wins a tie; then stable native edit order.
                    chosen = min(counts, key=lambda a: (-counts[a], a != KEEP, a))
                    depth, support = len(key) // 32, counts[chosen]
                    break
            if chosen.pointer and not head:
                chosen = KEEP
            prefix = []
            if chosen.pointer:
                prefix = list(head)
                if chosen.pointer == 2:
                    prefix[0] = recase(prefix[0], self.upper)
            prefix.extend(chosen.prefix)
            first = recase(words[0], self.lower) if chosen.lower else words[0]
            groups.append([*prefix, first, *words[1:]])
            trace.append(
                dict(
                    context_words=depth,
                    support=support,
                    inserted_words=len(prefix),
                    head_pointer=chosen.pointer,
                    recase_initial=chosen.lower,
                    changed=groups[-1] != words,
                )
            )
        return groups, {"clauses": trace, "changed": any(t["changed"] for t in trace)}


class OpeningFit:
    def __init__(self, stops, closers):
        self.stops, self.closers = stops, closers
        self.upper, self.lower = {}, {}
        self.tables = defaultdict(Counter)

    def observe(self, head, full, cut, erased, pointer):
        if not head or not 0 < cut < len(full) or len(erased) != len(full) - cut:
            raise ValueError("Invalid witnessed opening span")
        if (
            erased[1:] != full[cut + 1 :]
            or erased[0][CELL_BYTES:] != full[cut][CELL_BYTES:]
        ):
            raise ValueError("Witness changed a protected source suffix")
        if pointer not in (0, 1, 2):
            raise ValueError("Unknown head pointer")

        def record_pair(low, high):
            if (
                self.lower.setdefault(high, low) != low
                or self.upper.setdefault(low, high) != high
            ):
                raise ValueError("Ambiguous case witness")

        if pointer:
            visible = full[: len(head)]
            if (
                cut < len(head)
                or visible[1:] != head[1:]
                or visible[0][CELL_BYTES:] != head[0][CELL_BYTES:]
            ):
                raise ValueError("Head pointer differs from the depicted subject")
            if pointer == 1 and visible[0] != head[0]:
                raise ValueError("Literal head copy differs")
            if pointer == 2:
                record_pair(head[0][:CELL_BYTES], visible[0][:CELL_BYTES])
        lower = erased[0] != full[cut]
        if lower:
            record_pair(full[cut][:CELL_BYTES], erased[0][:CELL_BYTES])
        edit = Edit(pointer, tuple(full[len(head) if pointer else 0 : cut]), lower)
        for inp, action in ((erased, edit), (full, KEEP)):
            for k in keys(inp):
                self.tables[k][action] += 1

    def save(self, model_dir):
        actions = sorted({a for counts in self.tables.values() for a in counts})
        ids = {a: i for i, a in enumerate(actions)}
        packet = dict(
            version=1,
            stops=sorted(g.hex() for g in self.stops),
            closers=sorted(g.hex() for g in self.closers),
            upper=sorted((x.hex(), y.hex()) for x, y in self.upper.items()),
            lower=sorted((x.hex(), y.hex()) for x, y in self.lower.items()),
            actions=[
                [a.pointer, [w.hex() for w in a.prefix], a.lower] for a in actions
            ],
            counts=[
                [k.hex(), sorted((ids[a], v) for a, v in counts.items())]
                for k, counts in sorted(self.tables.items())
            ],
        )
        path = Path(model_dir) / CHECKPOINT
        path.write_bytes(
            gzip.compress(
                json.dumps(packet, separators=(",", ":")).encode(),
                compresslevel=6,
                mtime=0,
            )
        )
