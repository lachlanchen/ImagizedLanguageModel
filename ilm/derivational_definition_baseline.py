"""Retrieve an intact FIT definition or apply an attested spelling/gloss frame."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import re

import numpy as np
from scipy.sparse import csr_matrix

DEFAULT = (
    Path(__file__).resolve().parents[1] / "models/derivational_definition_baseline"
)
POLICIES = ("nearest", "donor_program", "common", "vote")
FORMS = (
    "identity",
    "s",
    "es",
    "ies",
    "ed",
    "d",
    "ied",
    "double_ed",
    "ing",
    "drop_e_ing",
    "ie_ying",
    "double_ing",
    "er",
    "r",
    "ier",
    "double_er",
    "est",
    "st",
    "iest",
    "double_est",
)
CASE = ("keep", "lower", "capitalize")
GLOSS = ("full", "trim", "drop_lead") + tuple(
    f"{end}_{n}" for end in ("prefix", "suffix") for n in range(2, 9)
)
WORD = re.compile(r"\w+", re.ASCII)


def sha(raw):
    return sha256(raw).hexdigest()


def _inflect(word, operation):
    if operation == "identity":
        return word
    if not word or not word[-1].isascii() or not word[-1].isalpha():
        return None
    w = word.lower()
    consonant_y = len(w) > 1 and w.endswith("y") and w[-2] not in "aeiou"
    sibilant = w.endswith(("s", "x", "z", "ch", "sh", "o"))
    double = re.search(r"[^aeiou][aeiou][bcdfghjklmnpqrstvz]$", w) is not None
    if operation.startswith("double_"):
        return word + word[-1] + operation[7:] if double else None
    if operation in ("ies", "ied", "ier", "iest"):
        return word[:-1] + operation if consonant_y else None
    if operation == "ie_ying":
        return word[:-2] + "ying" if w.endswith("ie") else None
    if operation == "drop_e_ing":
        return (
            word[:-1] + "ing"
            if w.endswith("e") and not w.endswith(("ee", "ye"))
            else None
        )
    if operation == "es":
        return word + "es" if sibilant else None
    if operation == "s" and (consonant_y or sibilant):
        return None
    if operation in ("d", "r", "st"):
        return word + operation if w.endswith("e") else None
    if operation in ("ed", "er", "est") and (consonant_y or w.endswith("e")):
        return None
    return word + operation


def _gloss(text, operation):
    value = text.strip()
    if operation == "full":
        return value
    value = value.rstrip(".!?;:").rstrip()
    if operation == "trim":
        return value
    value = re.sub(r"^(?:an?|the|to)\s+", "", value, count=1, flags=re.I)
    if operation == "drop_lead":
        return value
    end, count = operation.split("_")
    spans = list(WORD.finditer(value))
    n = int(count)
    if len(spans) < n:
        return None
    selected = spans[:n] if end == "prefix" else spans[-n:]
    return value[selected[0].start() : selected[-1].end()]


def surface(source, atom):
    field, operation, casing = atom
    if field == "literal":
        return operation
    raw = (
        _gloss(source[field], operation)
        if field == "base_gloss"
        else _inflect(source[field], operation)
    )
    if not raw:
        return None
    if casing == "lower":
        return raw.lower()
    if casing == "capitalize":
        return raw[0].upper() + raw[1:]
    return raw


def input_span(source, atom):
    """Locate the original pictured input cells used by the operation."""
    field, operation, _ = atom
    if field == "literal":
        return None
    text = source[field]
    if field != "base_gloss":
        return [0, len(text)]
    raw = _gloss(text, operation)
    start = text.rfind(raw) if operation.startswith("suffix_") else text.find(raw)
    if start < 0:
        raise ValueError("Copy span cannot be located on its pictured source")
    return [start, start + len(raw)]


def candidates(source):
    """Prefer stable field/edit priority when two rules reproduce the same donor cells."""
    unique = {}
    for field in ("base", "head", "base_gloss"):
        for operation in GLOSS if field == "base_gloss" else FORMS:
            for casing in CASE:
                atom = (field, operation, casing)
                value = surface(source, atom)
                if value:
                    unique.setdefault(value, atom)
    return unique


def induce(source, target):
    starts = defaultdict(list)
    for text, atom in candidates(source).items():
        start = 0
        while (pos := target.find(text, start)) != -1:
            end = pos + len(text)
            if (
                pos == 0
                or not (WORD.fullmatch(target[pos - 1]) and WORD.fullmatch(text[0]))
            ) and (
                end == len(target)
                or not (WORD.fullmatch(text[-1]) and WORD.fullmatch(target[end]))
            ):
                starts[pos].append((len(text), atom))
            start = pos + 1
    program = []
    pos = literal_start = 0
    while pos < len(target):
        if pos not in starts:
            pos += 1
            continue
        length, atom = max(starts[pos], key=lambda pair: pair[0])
        if pos > literal_start:
            program.append(("literal", target[literal_start:pos], "keep"))
        program.append(atom)
        pos += length
        literal_start = pos
    if literal_start < len(target):
        program.append(("literal", target[literal_start:], "keep"))
    result = tuple(program)
    if "".join(surface(source, a) for a in result) != target:
        raise ValueError("Induced program failed donor replay")
    return result


def render(source, program):
    parts = [surface(source, atom) for atom in program]
    return None if None in parts else "".join(parts)


def gram_counts(text, kind):
    text = text.lower()
    if kind == "char":
        return Counter(text[i : i + 3] for i in range(len(text) - 2))
    words = WORD.findall(text)
    return Counter(words + [a + " " + b for a, b in zip(words, words[1:])])


class CosineIndex:
    def __init__(self, texts, kind):
        self.kind = kind
        self.terms = {}
        ptr = [0]
        indices, values = [], []
        frequencies = Counter()
        for text in texts:
            counts = gram_counts(text, kind)
            for term, n in counts.items():
                index = self.terms.setdefault(term, len(self.terms))
                indices.append(index)
                values.append(n)
                frequencies[index] += 1
            ptr.append(len(values))
        self.idf = np.array(
            [
                1 + np.log((len(texts) + 1) / (frequencies[i] + 1))
                for i in range(len(self.terms))
            ]
        )
        matrix = csr_matrix(
            (
                np.asarray(values) * self.idf[np.array(indices, dtype=np.int32)],
                indices,
                ptr,
            ),
            shape=(len(texts), len(self.terms)),
        )
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        self.matrix = matrix.multiply((1 / np.maximum(norms, 1e-30))[:, None]).tocsr()

    def query(self, text):
        counts = gram_counts(text, self.kind)
        terms = [(self.terms[t], n) for t, n in counts.items() if t in self.terms]
        if not terms:
            return np.zeros(self.matrix.shape[0])
        ix, n = zip(*terms)
        weights = self.idf[list(ix)] * n
        weights /= np.linalg.norm(weights)
        col = csr_matrix((weights, (ix, [0] * len(ix))), shape=(len(self.terms), 1))
        return (self.matrix @ col).toarray().ravel()


def bigrams(text):
    if not text:
        return frozenset()
    text = "^" + text.lower() + "$"
    return frozenset(zip(text, text[1:]))


def dice(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def quality(answer, target):
    if not answer or not target:
        return 0.0
    scores = []
    for n in range(1, 7):
        a = Counter(answer[i : i + n] for i in range(len(answer) - n + 1))
        b = Counter(target[i : i + n] for i in range(len(target) - n + 1))
        if a or b:
            scores.append(
                2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values()))
            )
    return 0.5 * (answer == target) + 0.5 * np.mean(scores)


class Baseline:
    def __init__(self, rows, selection=None):
        self.rows = rows
        self.by_affix = defaultdict(list)
        self.programs = []
        self.program_ids = []
        unique = {}
        self.targets = set()
        self.groups = []
        self.spellings = []
        for i, r in enumerate(rows):
            self.by_affix[r["affix"]].append(i)
            self.groups.append(r["group"])
            self.targets.update(r["targets"])
            self.spellings.append((bigrams(r["base"]), bigrams(r["head"])))
            addresses = {}
            for k, program in enumerate(r["programs"]):
                p = tuple(map(tuple, program))
                if p not in unique:
                    unique[p] = len(self.programs)
                    self.programs.append(p)
                addresses.setdefault(unique[p], k)
            self.program_ids.append(addresses)
        texts = [r["base_gloss"] for r in rows]
        self.indexes = [CosineIndex(texts, kind) for kind in ("word", "char")]
        self.all = list(range(len(rows)))
        self.selection = selection or {"global": "nearest", "affixes": {}}

    @classmethod
    def load(cls, directory=DEFAULT):
        path = Path(directory)
        f = json.loads((path / "fit.json").read_bytes())
        raw = (path / "model.json.gz").read_bytes()
        if sha(raw) != f["files"]["model.json.gz"]:
            raise ValueError("Changed definition model")
        state = json.loads(gzip.decompress(raw))
        return cls(state["rows"], state["selection"])

    def rank(self, source, exclude=None):
        def available(ids):
            return (
                ids
                if exclude is None
                else [i for i in ids if self.groups[i] != exclude]
            )

        ids = available(self.by_affix.get(source["affix"], [])) or available(self.all)
        if not ids:
            return [], np.empty(0)
        word, char = (ix.query(source["base_gloss"]) for ix in self.indexes)
        score = 0.5 * word + 0.2 * char
        base, head = bigrams(source["base"]), bigrams(source["head"])
        for i in ids:
            b, h = self.spellings[i]
            score[i] += 0.2 * dice(b, base) + 0.1 * dice(h, head)
        return sorted(ids, key=lambda i: (-score[i], i)), score

    def choose(self, source, ranked, scores, policy):
        """Return the training row, sense, and a replayable complete definition."""
        if not ranked:
            return None, None, None, ""
        nearest = ranked[0]
        fallback = nearest, 0, None, self.rows[nearest]["targets"][0]
        if policy == "nearest":
            return fallback
        weights = Counter()
        witnesses = {}
        counted = set()
        for rank, row in enumerate(ranked[:32] if policy == "vote" else ranked, 1):
            addressed = self.program_ids[row]
            for p, sense in addressed.items():
                witness = (row, sense)
                witnesses[p] = min(witness, witnesses.get(p, witness))
                if policy == "vote":
                    weights[p] += (1 + scores[row]) / (rank * len(addressed))
                elif (self.groups[row], p) not in counted:
                    weights[p] += 1
                    counted.add((self.groups[row], p))
        if policy == "donor_program":
            donors = self.program_ids[nearest]
            order = sorted(donors, key=lambda p: (-weights[p], donors[p]))
            witnesses = {p: (nearest, sense) for p, sense in donors.items()}
        else:
            order = sorted(weights, key=lambda p: (-weights[p], witnesses[p]))
        for p in order:
            program = self.programs[p]
            answer = render(source, program)
            if answer:
                row, sense = witnesses[p]
                return row, sense, program, answer
        return fallback

    def select(self):
        query_ids = sorted(
            self.all,
            key=lambda i: (
                sha(("deriv-definition-transfer-v1|" + self.rows[i]["id"]).encode()),
                i,
            ),
        )[:512]
        stats = defaultdict(lambda: defaultdict(list))
        ledger = []
        for i in query_ids:
            src = self.rows[i]
            ranked, scores = self.rank(src, exclude=src["group"])
            outputs = [self.choose(src, ranked, scores, p)[3] for p in POLICIES]
            values = [
                float(max(quality(answer, t) for t in src["targets"]))
                for answer in outputs
            ]
            for bucket in (None, src["affix"]):
                stats[bucket][src["group"]].append(values)
            ledger.append(
                dict(
                    id=src["id"], group=src["group"], affix=src["affix"], scores=values
                )
            )

        def average(group_rows):
            return np.mean(
                [np.mean(v, axis=0) for v in group_rows.values()], axis=0
            ).tolist()

        global_scores = average(stats[None])
        self.selection = {
            "global": POLICIES[int(np.argmax(global_scores))],
            "affixes": {},
        }
        by = {}
        for affix in self.by_affix:
            groups = stats[affix]
            means = average(groups) if groups else None
            if len(groups) >= 8:
                self.selection["affixes"][affix] = POLICIES[int(np.argmax(means))]
            by[affix] = dict(families=len(groups), scores=means)
        return dict(
            policies=POLICIES,
            rows=ledger,
            global_scores=global_scores,
            global_families=len(stats[None]),
            by_affix=by,
            selected=self.selection,
        )

    def _predict(self, src, png, mode, ranked, scores):
        from ilm import derivative_ink as codec

        if mode not in ("nearest", "transfer"):
            raise ValueError("Choose nearest or transfer")
        policy = (
            "nearest"
            if mode == "nearest"
            else self.selection["affixes"].get(src["affix"], self.selection["global"])
        )
        i, sense, program, answer = self.choose(src, ranked, scores, policy)
        donor = self.rows[i] if i is not None else None
        spans = []
        old_at = new_at = 0
        for atom in program or ():
            old, new = surface(donor, atom), surface(src, atom)
            spans.append(
                dict(
                    field=atom[0],
                    operation=atom[1],
                    case=atom[2],
                    donor_span=[old_at, old_at + len(old)],
                    input_span=input_span(src, atom),
                    donor_input_span=input_span(donor, atom),
                    output_span=[new_at, new_at + len(new)],
                )
            )
            old_at += len(old)
            new_at += len(new)
        output = codec.answer(answer)
        if codec.read_answer(output) != answer:
            raise ValueError("Output failed native character readback")
        return dict(
            png=output,
            length=len(answer),
            stop="eos" if answer else "empty",
            training_id=donor["id"] if donor else None,
            verbatim_train=answer in self.targets,
            trace=dict(
                mode=mode,
                policy=policy,
                source_sha256=sha(png),
                answer_sha256=sha(output),
                nearest_id=self.rows[ranked[0]]["id"] if ranked else None,
                nearest_similarity=float(scores[ranked[0]]) if ranked else None,
                training_id=donor["id"] if donor else None,
                training_sense_index=sense,
                spans=spans,
                changed_from_donor=bool(donor and donor["targets"][sense] != answer),
            ),
        )

    def predict(self, source_png, mode="transfer"):
        from ilm import derivative_ink as codec

        src = codec.read_source(source_png)
        ranked, scores = self.rank(src)
        return self._predict(src, source_png, mode, ranked, scores)

    def predict_all(self, source_png):
        from ilm import derivative_ink as codec

        src = codec.read_source(source_png)
        ranked, scores = self.rank(src)
        return {
            m: self._predict(src, source_png, m, ranked, scores)
            for m in ("transfer", "nearest")
        }
