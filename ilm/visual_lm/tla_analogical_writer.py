"""Transfer witnessed contiguous edits from pictured Egyptian–German training pairs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import sparse

WHITE = -1
UNKNOWN = -2
MODES = ("edited", "retrieval", "shuffled")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def read_words(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.mode != "L" or im.height != 32:
            raise ValueError("Expected a horizontal 32-pixel-high grayscale source")
        page = np.asarray(im)
        if im.width == 1 and np.all(page == 255):
            return ()
        if im.width % 32:
            raise ValueError("Source width is not a multiple of the native cell width")
        cells = page.reshape(32, -1, 32).transpose(1, 0, 2)
    words = [[]]
    for cell in cells:
        if np.all(cell == 255):
            words.append([])
        else:
            words[-1].append(sha256((255 - cell).tobytes()).hexdigest())
    return tuple(tuple(w) for w in words)


def flatten(words, separator=WHITE):
    sequence = []
    for i, w in enumerate(words):
        if i:
            sequence.append(separator)
        sequence.extend(w)
    return tuple(sequence)


def render(words, palette):
    cells = flatten(words, None)
    if not cells:
        image = Image.new("L", (1, 32), 255)
    else:
        blank = bytes(1024)
        raw = b"".join(blank if c is None else palette[c] for c in cells)
        ink = (
            np.frombuffer(raw, dtype=np.uint8)
            .reshape(-1, 32, 32)
            .transpose(1, 0, 2)
            .reshape(32, -1)
        )
        image = Image.fromarray(255 - ink)
    out = BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()


def features(sequence):
    result = Counter()
    for width in (1, 2, 3):
        for i in range(len(sequence) - width + 1):
            key = sequence[i : i + width]
            if any(v != WHITE for v in key):
                result[key] += 1
    return result


def bounds(a, b):
    """Return common prefix and nonoverlapping suffix lengths."""
    size = min(len(a), len(b))
    p = 0
    while p < size and a[p] == b[p]:
        p += 1
    s = 0
    while s < size - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return p, s


def substitution(a, b, white, maxlen):
    p, s = bounds(a, b)
    if not any(v != white for v in a[:p] + a[len(a) - s :]):
        return None
    old, new = a[p : len(a) - s], b[p : len(b) - s]
    if not (0 < len(old) <= maxlen and 0 < len(new) <= maxlen):
        return None
    if old == new or not all(any(v != white for v in side) for side in (old, new)):
        return None
    return p, s


def occurrences(seq, part):
    return (
        i for i in range(len(seq) - len(part) + 1) if seq[i : i + len(part)] == part
    )


def neighbors(seq, start, end):
    return (seq[start - 1] if start else None, seq[end] if end < len(seq) else None)


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    component: str
    source: tuple
    target: tuple
    cells: tuple


class Retrieval:
    def __init__(self, dictionary, idf, matrix):
        self.dictionary = dictionary
        self.idf = idf
        self.matrix = matrix
        self.transposed = matrix.T.tocsr()

    @staticmethod
    def make_row(counts, dictionary, idf):
        items = sorted(
            (dictionary[k], tf) for k, tf in counts.items() if k in dictionary
        )
        cols = [j for j, _ in items]
        vals = np.array([(1 + math.log(tf)) * idf[j] for j, tf in items])
        if cols:
            vals /= np.linalg.norm(vals)
        return cols, vals

    @classmethod
    def fit(cls, rows):
        df = Counter()
        for r in rows:
            df.update(features(r.cells).keys())
        keys = sorted(df)
        dictionary = {k: i for i, k in enumerate(keys)}
        idf = np.array([1 + math.log((1 + len(rows)) / (1 + df[k])) for k in keys])
        indptr = [0]
        indices = []
        values = []
        for r in rows:
            cols, vals = cls.make_row(features(r.cells), dictionary, idf)
            indices.extend(cols)
            values.extend(vals)
            indptr.append(len(indices))
        matrix = sparse.csr_matrix(
            (values, indices, indptr), shape=(len(rows), len(keys))
        )
        return cls(dictionary, idf, matrix)

    def scores(self, cells):
        columns, data = self.make_row(features(cells), self.dictionary, self.idf)
        query = sparse.csr_matrix(
            (data, columns, [0, len(columns)]), shape=(1, len(self.idf))
        )
        return (query @ self.transposed).toarray()[0]

    def training_pairs(self, rows):
        same = defaultdict(list)
        for j, r in enumerate(rows):
            same[r.cells].append(j)
        pairs = set()
        for lo in range(0, len(rows), 32):
            block = (self.matrix[lo : lo + 32] @ self.transposed).toarray()
            for i, scores in enumerate(block, lo):
                scores[same[rows[i].cells]] = 0
                valid = np.flatnonzero(scores > 0)
                if len(valid) > 32:
                    cut = np.partition(scores[valid], -32)[-32]
                    better = valid[scores[valid] > cut]
                    tied = valid[scores[valid] == cut]
                    valid = np.concatenate((better, tied[: 32 - len(better)]))
                for j in valid:
                    pairs.add((min(i, int(j)), max(i, int(j))))
        return sorted(pairs)


@dataclass(frozen=True, slots=True)
class Witness:
    before: int
    after: int
    sp: int
    ss: int
    tp: int
    ts: int


class EgyptianWriter:
    def __init__(self, rows, native_keys, palette, retrieval, witnesses):
        self.rows = rows
        self.by_id = {r.id: r for r in rows}
        self.native_keys = native_keys
        self.indices = {k: i for i, k in enumerate(native_keys)}
        self.palette = palette
        self.retrieval = retrieval
        self.train_outputs = {r.target for r in rows}
        self.rules = defaultdict(list)
        freqs = Counter()
        self.provenance = {}
        for w in witnesses:
            before, after = rows[w.before], rows[w.after]
            old = before.cells[w.sp : len(before.cells) - w.ss]
            new = after.cells[w.sp : len(after.cells) - w.ss]
            repl = after.target[w.tp : len(after.target) - w.ts]
            self.rules[old, new].append(w)
            freqs[repl] += 1
            self.provenance.setdefault(repl, (after.id, w.tp, w.tp + len(repl)))
        bins = defaultdict(list)
        for span, f in freqs.items():
            bins[len(span), f.bit_length() - 1].append(span)
        self.shuffle = {}

        def sortkey(v):
            return sha256(compact(self.expand(v))).digest(), v

        for spans in bins.values():
            order = sorted(spans, key=sortkey)
            self.shuffle.update(zip(order, order[1:] + order[:1]))

    def expand(self, words):
        return tuple(tuple(self.native_keys[c] for c in w) for w in words)

    def template(self, training_id):
        row = self.by_id[training_id]
        return dict(
            id=row.id,
            component=row.component,
            source=self.expand(row.source),
            target=self.expand(row.target),
        )

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        with gzip.open(path / "bank.json.gz", "rb") as f:
            d = json.load(f)
        keys = d["native_keys"]
        with gzip.open(path / "german_ink.bin.gz", "rb") as f:
            blobs = f.read()
        if len(blobs) != 1024 * len(d["output_ids"]):
            raise ValueError("Invalid German ink bank size")
        palette = {}
        for i, k in enumerate(d["output_ids"]):
            blob = blobs[1024 * i : 1024 * (i + 1)]
            if sha256(blob).hexdigest() != keys[k]:
                raise ValueError("Invalid native target tile")
            palette[k] = blob
        rows = []
        for id_, comp, src, tgt in d["rows"]:
            s = tuple(map(tuple, src))
            t = tuple(map(tuple, tgt))
            rows.append(Row(id_, comp, s, t, flatten(s)))
        retrieval = Retrieval(
            {tuple(k): i for i, k in enumerate(d["features"])},
            np.array(d["idf"]),
            sparse.load_npz(path / "source_index.npz"),
        )
        if retrieval.matrix.shape != (len(rows), len(retrieval.dictionary)):
            raise ValueError("Retrieval dimensions disagree")
        return cls(
            rows, keys, palette, retrieval, (Witness(*r) for r in d["witnesses"])
        )

    def select(self, cells):
        scores = self.retrieval.scores(cells)
        j = int(scores.argmax())
        if scores[j] <= 0:
            j = min(
                range(len(self.rows)),
                key=lambda i: (abs(len(self.rows[i].cells) - len(cells)), i),
            )
        return self.rows[j], float(scores[j])

    def choose_edit(self, row, cells):
        p, s = bounds(row.cells, cells)
        trace = dict(
            source_old=[p, len(row.cells) - s],
            source_new=[p, len(cells) - s],
            target_old=None,
            target_new=None,
            support=0,
            witness_ids=[],
            replacement=None,
            authentic_replacement=None,
            boundary_agreement=None,
        )
        spans = substitution(row.cells, cells, WHITE, 16)
        if spans is None:
            return None, dict(
                **trace,
                reason="exact_source"
                if row.cells == cells
                else "outside_source_edit_class",
            )
        src = (row.cells[p : len(row.cells) - s], cells[p : len(cells) - s])
        evidence = defaultdict(list)
        for w in self.rules.get(src, ()):
            a, b = self.rows[w.before], self.rows[w.after]
            if (
                row.component in (a.component, b.component)
                or a.cells in (row.cells, cells)
                or b.cells in (row.cells, cells)
            ):
                continue
            old = a.target[w.tp : len(a.target) - w.ts]
            new = b.target[w.tp : len(b.target) - w.ts]
            evidence[old, new].append(w)
        best = None
        winning = []
        outputs = set()
        for (old, new), proof in evidence.items():
            frames = set()
            flanks = set()
            for w in proof:
                a = self.rows[w.before]
                frames.add((a.cells[: w.sp], a.cells[len(a.cells) - w.ss :]))
                flanks.add(neighbors(a.target, w.tp, len(a.target) - w.ts))
            for i in occurrences(row.target, old):
                edge = neighbors(row.target, i, i + len(old))
                agree = max(int(edge[0] == u) + int(edge[1] == v) for u, v in flanks)
                rank = (len(frames), agree)
                if best is None or rank > best:
                    best = rank
                    winning = []
                    outputs = set()
                if rank == best:
                    outputs.add(row.target[:i] + new + row.target[i + len(old) :])
                    winning.append((i, old, new, proof))
        if not winning:
            reason = "old_span_absent" if evidence else "no_independent_witness"
            return None, dict(**trace, reason=reason)
        if len(outputs) > 1:
            return None, dict(
                **trace, reason="tied_distinct_outputs", tied_outputs=len(outputs)
            )
        i, old, new, proof = min(
            winning, key=lambda x: (x[0], x[1], x[2], x[3][0].before, x[3][0].after)
        )
        trace.update(
            reason="supported",
            target_old=[i, i + len(old)],
            target_new=[i, i + len(new)],
            support=best[0],
            boundary_agreement=best[1],
            witness_ids=[
                [self.rows[w.before].id, self.rows[w.after].id] for w in proof
            ],
            authentic_replacement=self.expand(new),
        )
        return (i, old, new), trace

    def predict_all(self, source_png):
        src = read_words(source_png)
        words = tuple(tuple(self.indices.get(k, UNKNOWN) for k in word) for word in src)
        cells = flatten(words)
        row, score = self.select(cells)
        choice, trace = self.choose_edit(row, cells)
        base = render(row.target, self.palette)
        result = {}
        for mode in MODES:
            out = row.target
            details = trace.copy()
            status = "retrieved" if mode == "retrieval" else "fallback"
            if mode == "retrieval":
                details.update(
                    reason="editing_disabled",
                    target_old=None,
                    target_new=None,
                    support=0,
                    boundary_agreement=None,
                    witness_ids=[],
                    replacement=None,
                    authentic_replacement=None,
                )
            elif choice is not None:
                i, old, authentic = choice
                new = self.shuffle[authentic] if mode == "shuffled" else authentic
                out = row.target[:i] + new + row.target[i + len(old) :]
                details.update(
                    replacement=self.expand(new),
                    target_new=[i, i + len(new)],
                    shuffle_identity=new == authentic,
                )
                loc = self.provenance[new]
                details["replacement_train_address"] = [loc[0], loc[1], loc[2]]
                status = "edited"
            result[mode] = dict(
                mode=mode,
                status=status,
                stop="end_of_template",
                length=len(flatten(out)),
                png=base if out == row.target else render(out, self.palette),
                base_png=base,
                training_id=row.id,
                retrieval_score=score,
                verbatim_train=out in self.train_outputs,
                changed=out != row.target,
                trace=details,
            )
        return result

    def predict(self, source_png, mode="edited"):
        if mode not in MODES:
            raise ValueError("Invalid translation mode")
        return self.predict_all(source_png)[mode]
