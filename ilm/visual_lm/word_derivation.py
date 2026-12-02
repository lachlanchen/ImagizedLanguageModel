"""Learned lexical transformations on aligned 32-pixel optical strips.

To emit a PNG from two PNGs:
python -m ilm.visual_lm.word_derivation --head head.png --key key.png --output reply.png
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 32
BLANK = bytes(SIDE**2)
Word = tuple[bytes, ...]
DEFAULT = (
    Path(__file__).resolve().parents[2]
    / "artifacts/optical_word_derivation/weights.json.gz"
)


def surface(image: Image.Image) -> Word:
    gray = np.asarray(image.convert("L"))
    if gray.shape[0] != SIDE or not gray.shape[1] or gray.shape[1] % SIDE:
        raise ValueError("Expected a one-line strip of aligned 32 by 32 cells")
    return tuple(
        tile.tobytes()
        for tile in (255 - gray).reshape(SIDE, -1, SIDE).transpose(1, 0, 2)
    )


def picture(word: Word) -> Image.Image:
    if not word:
        raise ValueError("An empty word has no reply strip")
    cells = np.frombuffer(b"".join(word), dtype=np.uint8).reshape(-1, SIDE, SIDE)
    return Image.fromarray(255 - cells.transpose(1, 0, 2).reshape(SIDE, -1))


@dataclass(frozen=True, order=True)
class Program:
    # Mode 0 replaces the two observed edges. Modes 1 and 2 take the first
    # or last 'size' cells. All three emit the middle from the *current* head.
    mode: int
    size: int
    drop_left: Word
    drop_right: Word
    add_left: Word
    add_right: Word

    def apply(self, head: Word):
        if self.mode == 0:
            lo = len(self.drop_left)
            end = len(head) - len(self.drop_right)
            # For an empty right drop end == len(head), so head[end:] is ().
            if (
                end <= lo
                or head[:lo] != self.drop_left
                or head[end:] != self.drop_right
            ):
                return None
            middle = head[lo:end]
        elif self.mode in (1, 2) and 0 < self.size < len(head):
            middle = head[: self.size] if self.mode == 1 else head[-self.size :]
        else:
            return None
        out = self.add_left + middle + self.add_right
        return out if len(out) <= 32 else None

    def needs_context(self):
        return self.mode != 0 or not (self.drop_left or self.drop_right)


def derive(head: Word, target: Word):
    """Longest positive contiguous match, ties by earliest head then target."""
    i, j, n = SequenceMatcher(None, head, target, autojunk=False).find_longest_match()
    if not n:
        return ()
    left, right = target[:j], target[j + n :]
    programs = [Program(0, 0, head[:i], head[i + n :], left, right)]
    if n < len(head):
        if i == 0:
            programs.append(Program(1, n, (), (), left, right))
        if i + n == len(head):
            programs.append(Program(2, n, (), (), left, right))
    return tuple(programs)


def contexts(head, size):
    """All non-overlapping prefix/suffix allocations of 'size' cells in total."""
    if size <= len(head):
        for left in range(size + 1):
            right = size - left
            yield head[:left], head[len(head) - right :]


def fragments(word):
    return {word[i : i + n] for n in (1, 2, 3) for i in range(len(word) - n + 1)}


def most(counter):
    return min(counter, key=lambda value: (-counter[value], value))


class Relation:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.answers = defaultdict(Counter)

    def observe(self, head, target):
        self.answers[head][target] += 1
        programs = derive(head, target)
        for p in programs:
            if p.apply(head) != target:
                raise ValueError("Fitting program fails its own training witness")
        for size in range(4):
            for ctx in contexts(head, size):
                self.counts[ctx].update(programs)
        return programs

    def index(self):
        # Controls have access to every eligible training target, even rows
        # with no aligned program. All ties use lexicographic raw glyph bytes.
        total = Counter()
        self.heads = sorted(self.answers)
        self.stored = []
        self.postings = defaultdict(list)
        self.nfrags = []
        for i, head in enumerate(self.heads):
            total.update(self.answers[head])
            self.stored.append(most(self.answers[head]))
            frags = fragments(head)
            self.nfrags.append(len(frags))
            for f in frags:
                self.postings[f].append(i)
        self.common = most(total)

    def nearest(self, head):
        fs = fragments(head)
        hits = Counter()
        for f in fs:
            hits.update(self.postings.get(f, ()))
        best, numer, denom = 0, 0, 1
        for i, overlap in hits.items():
            union = self.nfrags[i] + len(fs) - overlap
            cmp = overlap * denom - numer * union
            if cmp > 0 or (cmp == 0 and i < best):
                best, numer, denom = i, overlap, union
        return self.stored[best]

    def choose(self, head):
        pooled = self.counts.get(((), ()), {})
        for size in range(min(3, len(head)), -1, -1):
            votes = Counter()
            for ctx in contexts(head, size):
                votes.update(self.counts.get(ctx, {}))
            # Back off only after checking applicability of *every* candidate
            # at this specificity. A high-count inapplicable edit gets no vote.
            for p in sorted(votes, key=lambda p: (-votes[p], -pooled[p], p)):
                if size == 0 and p.needs_context():
                    continue
                out = p.apply(head)
                if out is not None:
                    return out, p
        return head, None


class WordDerivation:
    def __init__(self):
        self.relations = {}

    def observe(self, key, head, target):
        if key not in self.relations:
            self.relations[key] = Relation()
        return self.relations[key].observe(head, target)

    def index(self):
        for rel in self.relations.values():
            rel.index()

    def predict(self, head, key, arm="program"):
        if not 1 <= len(head) <= 32 or BLANK in head:
            raise ValueError("Expected a single word of 1 to 32 visible glyphs")
        if key not in self.relations:
            raise ValueError("Unknown pictured relation key")
        r = self.relations[key]
        if arm == "program":
            return r.choose(head)[0]
        if arm == "identity":
            return head
        if arm == "frequency":
            return r.common
        if arm == "nearest":
            return r.nearest(head)
        raise ValueError("Unknown arm")

    def answer(self, head: Image.Image, key: Image.Image, arm="program") -> Image.Image:
        return picture(self.predict(surface(head), surface(key), arm))

    def save(self, path):
        glyphs = {}

        def encode(word):
            return [glyphs.setdefault(c, len(glyphs)) for c in word]

        tables = []
        for key, r in sorted(self.relations.items()):
            programs = sorted(r.counts.get(((), ()), {}))
            ids = {p: i for i, p in enumerate(programs)}
            tables.append(
                dict(
                    key=encode(key),
                    programs=[
                        [
                            p.mode,
                            p.size,
                            encode(p.drop_left),
                            encode(p.drop_right),
                            encode(p.add_left),
                            encode(p.add_right),
                        ]
                        for p in programs
                    ],
                    counts=[
                        [
                            encode(left),
                            encode(right),
                            [[ids[p], v] for p, v in sorted(counts.items())],
                        ]
                        for (left, right), counts in sorted(r.counts.items())
                        if counts
                    ],
                    answers=[
                        [encode(h), [[encode(t), n] for t, n in sorted(ts.items())]]
                        for h, ts in sorted(r.answers.items())
                    ],
                )
            )
        packet = dict(version=1, glyphs=[g.hex() for g in glyphs], tables=tables)
        path.write_bytes(
            gzip.compress(
                json.dumps(packet, separators=(",", ":")).encode(),
                compresslevel=5,
                mtime=0,
            )
        )

    @classmethod
    def load(cls, path=DEFAULT):
        with gzip.open(path, "rt", encoding="utf8") as f:
            d = json.load(f)
        if d["version"] != 1:
            raise ValueError("Unsupported optical derivation weights")
        atoms = [bytes.fromhex(g) for g in d["glyphs"]]
        if any(len(g) != SIDE**2 for g in atoms):
            raise ValueError("Invalid optical alphabet")

        def decode(ids):
            return tuple(atoms[i] for i in ids)

        model = cls()
        for t in d["tables"]:
            r = Relation()
            programs = [
                Program(mode, size, decode(left), decode(right), decode(a), decode(b))
                for mode, size, left, right, a, b in t["programs"]
            ]
            for left, right, counts in t["counts"]:
                r.counts[decode(left), decode(right)] = Counter(
                    {programs[i]: n for i, n in counts}
                )
            for h, ts in t["answers"]:
                r.answers[decode(h)] = Counter({decode(word): n for word, n in ts})
            model.relations[decode(t["key"])] = r
        model.index()
        return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--arm",
        choices=("program", "identity", "frequency", "nearest"),
        default="program",
    )
    args = p.parse_args()
    model = WordDerivation.load(args.weights)
    with Image.open(args.head) as head, Image.open(args.key) as key:
        out = model.answer(head, key, args.arm)
    out.save(args.output, format="PNG", compress_level=3)


if __name__ == "__main__":
    main()
