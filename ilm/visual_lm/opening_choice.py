"""Learn partial splice boundaries and choose an opening from native source context."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer

from .clause_splice import _Page, _fit_head, _scores, _words
from .event_arguments import (
    _Lexicon,
    _Optics,
    _THREADS,
    _categories,
    _ink,
    _keys,
    _pool,
    _rates,
)
from .ink_spelling import CELL_BYTES
from .subject_route import _page_fold

BANK_PATH = (
    Path(__file__).resolve().parents[2]
    / "references/evidence/clause_opening_availability/bank.json"
)
BANK_SHA256 = "5ce903cd1c6d0a1a71bbd95be67a598405c50aede4380521d2626d37565340bf"
VERSION = "visual-opening-choice-1"
FEATURES = 131072
_COUNTERS = (
    "pages",
    "no_exact_cut",
    "exact_cut",
    "no_legal_suffix",
    "insufficient_suffix",
    "sufficient_resume",
    "empty",
    "copy_only",
    "bank_only",
    "both",
    "neither",
)


def load_opening_bank(path=BANK_PATH):
    """Recover the frozen bank in receipt order and authenticate every literal pixel."""
    from scripts.natural_reason_data import word

    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != BANK_SHA256:
        raise ValueError("Wrong opening-bank receipt")
    bank = []
    for entry in json.loads(raw)["entries"]:
        opening = tuple(word(token) for token in entry["first_spelling"])
        if [sha256(w).hexdigest() for w in opening] != entry["words_sha256"]:
            raise ValueError("Renderer differs from attested opening")
        bank.append(opening)
    return tuple(bank)


@dataclass
class _Event:
    words: np.ndarray
    plan: tuple
    fold: int
    bank_index: int
    empty: bool

    @property
    def copied(self):
        return self.plan[2] >= 0


def _label(words, targets, period, bank_index, counts):
    first, second = targets
    cut = len(first) - 1
    if not 1 <= cut < len(words) or first != words[:cut] + (period,):
        counts["no_exact_cut"] += 1
        return None
    counts["exact_cut"] += 1
    length = 0
    for w, t in zip(reversed(words[cut:]), reversed(second)):
        if w != t:
            break
        length += 1
    if length < 3 or 2 * length < len(second):
        counts["insufficient_suffix" if length else "no_legal_suffix"] += 1
        return (cut, -1, -1, -1), -1, False
    counts["sufficient_resume"] += 1
    resume = len(words) - length
    opening = second[:-length]
    if not opening:
        counts["empty"] += 1
        return (cut, resume, -1, -1), -1, True
    width = len(opening)
    start = next(
        (i for i in range(resume - width + 1) if words[i : i + width] == opening), -1
    )
    bank_id = bank_index.get(opening, -1)
    if start >= 0:
        counts["both" if bank_id >= 0 else "copy_only"] += 1
    else:
        counts["bank_only" if bank_id >= 0 else "neither"] += 1
    return (cut, resume, start, start + width if start >= 0 else -1), bank_id, False


def _token(key, w):
    return key[0].hex(), key[1].hex(), sha256(w[:CELL_BYTES]).hexdigest()


def _read(samples, period, bank):
    counts = Counter(dict.fromkeys(_COUNTERS, 0))
    addresses = {opening: i for i, opening in enumerate(bank) if opening}
    lexicon = _Lexicon({}, {}, {})
    endings, cells, tokens, events = [], [], [], []
    for _, source, targets in samples:
        counts["pages"] += 1
        words = _words(source)
        if len(words) < 2:
            raise ValueError("Training needs at least two source words")
        targets = tuple(_words(group) for group in targets)
        if len(targets) != 2 or not all(targets):
            raise ValueError("Training needs two nonempty native targets")
        label = _label(words, targets, period, addresses, counts)
        if label is None:
            continue
        plan, bank_id, empty = label
        keys = _ink(words)
        ids = lexicon.encode(keys, endings, cells)
        for i, k, w in zip(ids, keys, words, strict=True):
            if i == len(tokens):
                tokens.append(_token(k, w))
        events.append(_Event(ids, plan, _page_fold(keys), bank_id, empty))
    return (
        events,
        counts,
        lexicon,
        np.asarray(endings, np.intp),
        np.asarray(cells, np.intp),
        tokens,
    )


def _optical_tables(events, lexicon, endings, cells):
    counts = np.zeros((4, len(lexicon.whole), 13), np.int32)
    for event in events:
        table = counts[event.fold]
        w = event.words
        c, r, s, e = event.plan
        np.add.at(table[:, 0], w, 1)
        table[w[c], 1] += 1
        table[w[c - 1], 2] += 1
        if r < 0:
            continue
        np.add.at(table[:, 3], w[c:r], 1)
        table[w[r], 4] += 1
        table[w[r - 1], 5] += 1
        table[w[r], 11 if event.empty else 6] += 1
        if event.copied:
            table[w[s], 7] += 1
            table[w[e - 1], 8] += 1
            np.add.at(table[:, 9], w[s:e], 1)
            table[w[e], 10] += 1
            if s:
                table[w[s - 1], 12] += 1
    total = counts.sum(axis=0)
    whole = _categories(total[:, 0], lexicon.whole)
    endings_cat = _categories(
        _pool(total[:, :1], endings, len(lexicon.ending))[:, 0], lexicon.ending
    )
    optics = tuple(
        _Optics(
            lexicon, _rates(total - fold, endings, cells, lexicon), whole, endings_cat
        )
        for fold in counts
    )
    return optics, np.column_stack((whole, endings_cat[endings]))


def _context(tokens, cut, resume):
    n = len(tokens)

    def at(i):
        return tokens[i] if 0 <= i < n else ("missing",) * 3

    features = {}

    def position(field, i):
        for kind, value, weight in zip(
            ("whole", "ending", "initial"), at(i), (2, 1, 1), strict=True
        ):
            features[f"{field}/{kind}/{value}"] = weight

    for name, anchor in (("cut", cut), ("resume", resume)):
        for offset in range(-2, 3):
            position(f"{name}/{offset}", anchor + offset)
        features[f"{name}/pair/{at(anchor-1)[0]}/{at(anchor)[0]}"] = 2
    for i in range(3):
        position(f"first/{i}", i)
    for name, region in (
        ("prefix", tokens[:cut]),
        ("gap", tokens[cut:resume]),
        ("suffix", tokens[resume : resume + 6]),
    ):
        for whole, _, _ in region:
            features[f"{name}/{whole}"] = 1
    for name, value in (
        ("length", n // 4),
        ("cut", cut // 4),
        ("resume", resume // 4),
        ("gap", min(resume - cut, 8)),
    ):
        features[f"geometry/{name}/{value}"] = 1
    return features


def _hashed(rows):
    return FeatureHasher(
        n_features=FEATURES, input_type="dict", alternate_sign=False, dtype=np.float32
    ).transform(rows)


@dataclass
class _Contexts:
    idf: TfidfTransformer
    index: object
    labels: np.ndarray

    @classmethod
    def fit(cls, events, tokens):
        # Only licensed resumes reach this table, including unwriteable openings.
        sparse = _hashed(
            _context([tokens[i] for i in e.words], *e.plan[:2]) for e in events
        )
        idf = TfidfTransformer()
        index = idf.fit_transform(sparse).T.tocsr()
        labels = np.empty((len(events), 2), np.int32)
        # Duplicate labels carry one full vote. Distinct labels split it evenly.
        for i, e in enumerate(events):
            if e.copied:
                labels[i] = (2, 3 + e.bank_index if e.bank_index >= 0 else 2)
            elif e.empty:
                labels[i] = 1
            elif e.bank_index >= 0:
                labels[i] = 3 + e.bank_index
            else:
                labels[i] = 0
        return cls(idf, index, labels)

    def votes(self, tokens, cut, resume, bank_size):
        query = self.idf.transform(_hashed([_context(tokens, cut, resume)]))
        hits = (query @ self.index).tocoo()
        nearest = np.lexsort((hits.col, -hits.data))[:48]
        mass = np.zeros(3 + bank_size)
        if not len(nearest):
            return mass, 0.0
        score = hits.data[nearest].astype(np.float64)
        weights = score**4
        weights /= 2 * weights.sum()
        for k in range(2):
            np.add.at(mass, self.labels[hits.col[nearest], k], weights)
        return mass, float(score[0])


def _pointer(head, page, lo, stop, anchors):
    positions = np.arange(lo, stop)
    return softmax(_scores(head, page, positions, anchors))


@dataclass
class OpeningChoiceWriter:
    period: bytes
    bank: tuple
    optics: tuple
    heads: dict
    contexts: _Contexts | None
    metadata: dict

    @classmethod
    def fit(cls, samples, *, period, bank=None):
        """Fit once on (ID, source words, (first target, second target)) native rows."""
        _keys(period)
        bound = bank is None or isinstance(bank, (Path, str))
        if bound:
            bank = load_opening_bank(BANK_PATH if bank is None else bank)
        bank = tuple(_words(opening) for opening in bank)
        if len(set(bank)) != len(bank) or any(len(opening) > 4 for opening in bank):
            raise ValueError(
                "Bank entries must be distinct openings of zero to four words"
            )
        with _THREADS.limit(limits=1):
            events, counts, lexicon, endings, cells, tokens = _read(
                samples, period, bank
            )
            if not counts["pages"]:
                raise ValueError("Empty training stream")
            optics = ()
            heads = {}
            contexts = None
            if events:
                optics, ids = _optical_tables(events, lexicon, endings, cells)
                resumes = [e for e in events if e.plan[1] >= 0]
                copies = [e for e in resumes if e.copied]
                for name, k, rows in (
                    ("cut", 0, events),
                    ("resume", 1, resumes),
                    ("start", 3, copies),
                    ("end", 4, copies),
                ):
                    if rows:
                        heads[name] = _fit_head(k, rows, optics, ids)
                if resumes:
                    contexts = _Contexts.fit(resumes, tokens)
        metadata = dict(
            version=VERSION,
            supervision=dict(counts),
            bank_sha256=BANK_SHA256 if bound else None,
            bank_word_sha256=[[sha256(w).hexdigest() for w in g] for g in bank],
            period_sha256=sha256(period).hexdigest(),
            bank_entries=len(bank),
            context_rows=counts["sufficient_resume"],
            pointer_rows={
                "cut": counts["exact_cut"],
                "resume": counts["sufficient_resume"],
                "start": counts["both"] + counts["copy_only"],
                "end": counts["both"] + counts["copy_only"],
            },
        )
        return cls(period, bank, optics, heads, contexts, metadata)

    def plan(self, words, *, bank=True):
        """Return a JSON-safe source-only decision, including boundary and opening scores."""
        words = tuple(words)
        keys = _ink(words)
        n = len(words)
        result = dict(
            action="identity",
            cut=None,
            resume=None,
            start=None,
            end=None,
            bank_index=None,
            reason="short_source",
            cut_mass=None,
            resume_mass=None,
            similarity=None,
            opening_mass=None,
            unavailable_mass=None,
        )
        if n < 4:
            return result
        if self.contexts is None:
            result["reason"] = "no_resume_supervision"
            return result
        with _THREADS.limit(limits=1):
            page = _Page.build(*self.optics[_page_fold(keys)].page(keys))
            p = _pointer(self.heads["cut"], page, 1, n, ())
            cut = int(p.argmax()) + 1
            result.update(cut=cut, cut_mass=float(p[cut - 1]))
            if cut > n - 3 or result["cut_mass"] < 0.15:
                result["reason"] = "unsupported_cut"
                return result
            p = _pointer(self.heads["resume"], page, cut, n - 2, (cut,))
            resume = cut + int(p.argmax())
            result.update(resume=resume, resume_mass=float(p[resume - cut]))
            if result["resume_mass"] < 0.15:
                result["reason"] = "uncertain_resume"
                return result
            tokens = [_token(k, w) for k, w in zip(keys, words, strict=True)]
            votes, similarity = self.contexts.votes(tokens, cut, resume, len(self.bank))
            result.update(unavailable_mass=float(votes[0]), similarity=similarity)
            if similarity < 0.15:
                result["reason"] = "distant_context"
                return result
            return self._choose(words, page, result, votes, bank)

    def _choose(self, words, page, result, votes, allow_bank):
        cut, resume = result["cut"], result["resume"]
        # Pool routes by actual emitted bytes. Remember the strongest individual witness.
        masses = {}
        witnesses = {}

        def add(opening, mass, action, start=None, end=None, index=None):
            if mass > 0:
                masses[opening] = masses.get(opening, 0.0) + mass
                if opening not in witnesses or mass > witnesses[opening][0]:
                    witnesses[opening] = (mass, action, start, end, index)

        if votes[2] > 0:
            starts = _pointer(self.heads["start"], page, 0, resume, (cut, resume))
            for i in np.argsort(-starts, kind="stable")[:4]:
                start = int(i)
                ends = _pointer(
                    self.heads["end"], page, start + 1, resume + 1, (cut, resume, start)
                )
                for end, p in enumerate(ends, start + 1):
                    add(
                        words[start:end],
                        float(votes[2] * starts[i] * p),
                        "copy",
                        start,
                        end,
                    )
        add((), float(votes[1]), "empty")
        if allow_bank:
            for i, p in enumerate(votes[3:]):
                add(self.bank[i], float(p), "bank", index=i)
        result["reason"] = "unsupported_opening"
        if masses:
            winner = max(masses, key=masses.get)
            score = masses[winner]
            result["opening_mass"] = score
            if score >= 0.12 and score >= 0.35 * votes[0]:
                _, action, start, end, index = witnesses[winner]
                result.update(
                    action=action,
                    start=start,
                    end=end,
                    bank_index=index,
                    reason="accepted",
                )
        return result

    def write(self, words, *, bank=True):
        """Write one preserved source or two native clauses, with bank routes optional."""
        words = tuple(words)
        plan = self.plan(words, bank=bank)
        action = plan["action"]
        if action == "identity":
            return (words,)
        if action == "bank":
            opening = self.bank[plan["bank_index"]]
        elif action == "copy":
            opening = words[plan["start"] : plan["end"]]
        else:
            opening = ()
        return words[: plan["cut"]] + (self.period,), opening + words[plan["resume"] :]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as td:
            staged = Path(td) / "model"
            with staged.open("wb") as stream:
                pickle.dump(self, stream, protocol=5)
            staged.replace(path)

    @classmethod
    def load(cls, path):
        """Restore a trusted local opening-choice model and its native bank."""
        with Path(path).open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls) or model.metadata["version"] != VERSION:
            raise ValueError("Expected a saved opening-choice writer")
        return model
