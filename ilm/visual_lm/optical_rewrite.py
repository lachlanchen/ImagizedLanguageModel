"""Learn and apply local substitutions on sequences of aligned word images."""

from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .natural_reason import CELL, picture, read_runs


def optical_words(image):
    return [run for line in read_runs(image) for run in line]


def member(archive, path, data, *, compress=False):
    """Write stable archive bytes, including member timestamps and permissions."""
    info = ZipInfo(path)
    info.external_attr = 0o600 << 16
    if compress:
        info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data)


class OpticalVotes:
    """Count a transformation at most once per independent source group."""

    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(set))
        self.pool = {}
        self.alignments = 0

    def observe(self, group, original, simplified):
        self.alignments += 1
        align = SequenceMatcher(None, original, simplified, autojunk=False)
        for tag, a, b, c, d in align.get_opcodes():
            if tag == "replace" and 1 <= b - a <= 4 and 1 <= d - c <= 4:
                left = tuple(self.pool.setdefault(w, w) for w in original[a:b])
                right = tuple(self.pool.setdefault(w, w) for w in simplified[c:d])
                self.groups[left][right].add(group)

    def save(self, path):
        rules, ink = [], {}

        def ids(words):
            result = []
            for w in words:
                key = sha256(w).hexdigest()
                if ink.setdefault(key, w) != w:
                    raise ValueError("Word-image digest collision")
                result.append(key)
            return result

        for left, alternatives in self.groups.items():
            right, supporting = max(alternatives.items(), key=lambda p: len(p[1]))
            total = sum(map(len, alternatives.values()))
            if len(supporting) >= 3 and 10 * len(supporting) >= 7 * total:
                rules.append(dict(source=ids(left), output=ids(right),
                                  groups=sorted(supporting), votes=total))
        rules.sort(key=lambda r: r["source"])
        with ZipFile(path, "w") as archive:
            member(archive, "rules.json", json.dumps(rules).encode(), compress=True)
            for key in sorted(ink):
                member(archive, "ink/" + key, ink[key], compress=True)
        return len(rules)


class OpticalRewrite:
    """One greedy longest-match pass. The only inference input is a raster."""

    def __init__(self, path):
        with ZipFile(path) as archive:
            rows = json.loads(archive.read("rules.json"))
            keys = {key for row in rows for field in ("source", "output") for key in row[field]}
            ink = {key: archive.read("ink/" + key) for key in keys}
        for key, w in ink.items():
            if not w or len(w) % CELL**2 or sha256(w).hexdigest() != key:
                raise ValueError("Invalid stored word image")
        self.rules = {}
        for row in rows:
            old = tuple(ink[k] for k in row["source"])
            new = tuple(ink[k] for k in row["output"])
            n = len(set(row["groups"]))
            if (old in self.rules or old == new or not 1 <= len(old) <= 4
                    or not 1 <= len(new) <= 4 or n != len(row["groups"])
                    or n < 3 or not n <= row["votes"] or 10*n < 7*row["votes"]):
                raise ValueError("Invalid optical rule")
            self.rules[old] = new

    def rewrite(self, image):
        words = optical_words(image)
        output, edits = [], []
        i = 0
        while i < len(words):
            for size in range(min(4, len(words) - i), 0, -1):
                replacement = self.rules.get(tuple(words[i:i+size]))
                if replacement is not None:
                    output.extend(replacement)
                    edits.append((i, size, len(replacement)))
                    i += size
                    break
            else:
                output.append(words[i])
                i += 1
        return (picture(output) if edits else image.copy()), edits
