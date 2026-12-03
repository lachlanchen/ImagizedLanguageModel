"""Source-attributed optical retrieval, passage copying and learned commentary frames."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import heapq
import math

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

LIMIT = 256
HEAD, LEMMA, QUOTE = "@head", "@lemma", "@passage"
BARE = (QUOTE,)
BINS = 1024
DENSE = 13


@dataclass(frozen=True)
class Unit:
    keys: tuple
    # Can this intact unit be followed by the next intact unit within the same attribution scope?
    join_next: bool = False


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    keys: tuple


def candidates(units):
    result = []
    for i, u in enumerate(units):
        if not 0 < len(u.keys) <= LIMIT:
            raise ValueError("Input must contain intact eligible source units")
        result.append(Candidate(i, i + 1, u.keys))
        if u.join_next and i + 1 < len(units):
            pair = u.keys + units[i + 1].keys
            if len(pair) <= LIMIT:
                result.append(Candidate(i, i + 2, pair))
    return result


def terms(seq):
    return Counter(seq), Counter(zip(seq, seq[1:]))


def cosine(a, b):
    den = math.sqrt(sum(x * x for x in a.values()) * sum(x * x for x in b.values()))
    return sum(v * b.get(t, 0) for t, v in a.items()) / den if den else 0.0


def longest_shared(a, b):
    """Longest common contiguous run, with source/target start tie-break."""
    matches = defaultdict(list)
    for j, k in enumerate(b):
        matches[k].append(j)
    previous = {}
    answer = (0, 0, 0)
    for i, k in enumerate(a):
        current = {}
        for j in matches[k]:
            length = previous.get(j - 1, 0) + 1
            current[j] = length
            choice = (length, -(i + 1 - length), -(j + 1 - length))
            if choice > answer:
                answer = choice
        previous = current
    length, x, y = answer
    return length, -x, -y


@lru_cache(maxsize=32768)
def bucket(term):
    raw = (term if isinstance(term, str) else "/".join(term)).encode("ascii")
    h = sha256(raw).digest()
    return int.from_bytes(h[:4], "big") % BINS, (1 if h[4] & 1 else -1)


class Lexicon:
    def __init__(self, docs):
        self.df = [Counter(), Counter()]
        n = 0
        length = [0, 0]
        for seq in docs:
            bags = terms(seq)
            n += 1
            for k, bag in enumerate(bags):
                self.df[k].update(bag.keys())
                length[k] += bag.total()
        self.n = n
        self.avg = [max(1, x / max(1, n)) for x in length]

    def bm25(self, q, d, k):
        total = 0.0
        normal = 1.2 * (0.25 + 0.75 * d.total() / self.avg[k])
        for t, w in q.items():
            tf = d.get(t, 0)
            if tf:
                df = self.df[k][t]
                idf = math.log1p((self.n - df + 0.5) / (df + 0.5))
                total += w * idf * tf * 2.2 / (tf + normal)
        return total


def hashed(bags, offset):
    out = Counter()
    for bag in bags:
        for t, n in bag.items():
            h, sign = bucket(t)
            out[offset + h] += sign * n
    return out


def feature_rows(lex, head, lemma, units, opts):
    # Concatenate the unigram queries while avoiding an invented head–lemma bigram.
    lb = terms(lemma)
    hb = terms(head)
    q = [ll + hh for ll, hh in zip(lb, hb, strict=True)]
    lhash = hashed(lb, DENSE)
    encoded = []
    bm = []
    for opt in opts:
        db = terms(opt.keys)
        scores = [lex.bm25(q[k], db[k], k) for k in (0, 1)]
        sims = [cosine(lb[k], db[k]) for k in (0, 1)]
        denom = [sum(lb[k].values()) or 1 for k in (0, 1)]
        coverage = [sum((lb[k] & db[k]).values()) / denom[k] for k in (0, 1)]
        dense = [
            *scores,
            *sims,
            *coverage,
            float(bool(set(head) & set(opt.keys))),
            longest_shared(lemma, opt.keys)[0],
            float(len(lemma)),
            float(len(opt.keys)),
            len(opt.keys) / max(1, len(lemma)),
            opt.start / max(1, len(units) - 1),
            float(opt.end - opt.start == 2),
        ]
        row = {i: val for i, val in enumerate(dense) if val}
        row.update(lhash)
        row.update(hashed(db, DENSE + BINS))
        encoded.append(row)
        bm.append(sum(scores))
    return encoded, bm


def difference(lhs, rhs):
    return {
        k: d for k in lhs.keys() | rhs.keys() if (d := lhs.get(k, 0) - rhs.get(k, 0))
    }


def matrix(rows):
    indices = []
    values = []
    indptr = [0]
    for r in rows:
        for k, v in r.items():
            indices.append(k)
            values.append(v)
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (values, indices, indptr), shape=(len(rows), DENSE + 2 * BINS), dtype=float
    )


def fit_slopes(rows, weights):
    x = matrix(rows)
    w = np.array(weights, dtype=float)
    w /= w.sum()
    # The ordered positive/negative comparison and its reverse have mean difference zero.
    scale = np.sqrt(np.asarray(x.power(2).T @ w).ravel())
    scale[scale == 0] = 1
    x = (x.multiply(1 / scale)).tocsr()

    def objective(v):
        z = x @ v
        return float(w @ np.logaddexp(0, -z) + 0.01 * (v @ v)), np.asarray(
            x.T @ (-w * expit(-z))
        ).ravel() + 0.02 * v

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=250, ftol=1e-12, gtol=1e-7),
    )
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"Passage ranking failed: {fit.message}")
    return fit.x / scale, dict(iterations=fit.nit, objective=float(fit.fun))


def qualified_windows(pieces):
    """Exact five-tile windows inside the training qualification's surviving Han runs."""
    return {
        tuple(piece[i : i + 5]) for _, piece in pieces for i in range(len(piece) - 4)
    }


def alignment(source_runs, target_runs, lemma):
    banned = {tuple(lemma[i : i + 5]) for i in range(len(lemma) - 4)}
    # Search via five-gram seeds so short phonological or lemma-only hits never
    # displace a genuinely explanatory run. Offset ties follow the registration.
    best = (0, 0, 0)
    for target_offset, t in target_runs:
        by_window = defaultdict(list)
        for j in range(len(t) - 4):
            w = t[j : j + 5]
            if w not in banned:
                by_window[w].append(j)
        for source_offset, s in source_runs:
            for i in range(len(s) - 4):
                for j in by_window.get(s[i : i + 5], ()):
                    left = 0
                    right = 5
                    while (
                        i - left > 0
                        and j - left > 0
                        and s[i - left - 1] == t[j - left - 1]
                    ):
                        left += 1
                    while (
                        i + right < len(s)
                        and j + right < len(t)
                        and s[i + right] == t[j + right]
                    ):
                        right += 1
                    rank = (
                        right + left,
                        -(target_offset + j - left),
                        -(source_offset + i - left),
                    )
                    if rank > best:
                        best = rank
    return best[0], -best[1], -best[2]


def induce_frame(target, head, lemma, lo, n, allow):
    def side(seq):
        result = []
        while seq:
            match = next(
                (
                    (text, marker)
                    for text, marker in sorted(
                        ((lemma, LEMMA), (head, HEAD)), key=lambda v: -len(v[0])
                    )
                    if text and seq[: len(text)] == text
                ),
                None,
            )
            if match:
                text, marker = match
                result.append(marker)
                seq = seq[len(text) :]
            elif seq[0] in allow:
                result.append(seq[0])
                seq = seq[1:]
            else:
                return None
            if len(result) > 8:
                return None
        return tuple(result)

    if not n:
        return None
    before = side(target[:lo])
    after = side(target[lo + n :])
    return None if before is None or after is None else before + (QUOTE,) + after


def expand(frame, head, lemma, quote):
    parts = {HEAD: head, LEMMA: lemma, QUOTE: quote}
    return tuple(k for token in frame for k in parts.get(token, (token,)))


@dataclass
class Example:
    id: str
    family: str
    head: tuple
    lemma: tuple
    note: tuple
    units: tuple
    target_runs: tuple
    unit_runs: tuple


class PassageWriter:
    def __init__(self, examples, allow, palette, citation_markers=()):
        self.citation_markers = frozenset(citation_markers)
        # One document-frequency contribution per supplied (family, edition unit
        # position) even when many notes attach to the same pictured evidence.
        source_docs = {}
        for e in examples:
            source_docs.setdefault(e.family, e.units)
        self.lex = Lexicon(u.keys for units in source_docs.values() for u in units)
        pref = []
        frame_obs = []
        audit = Counter()
        feature_cache = {}
        last_family = None
        for e in examples:
            audit["links"] += 1
            if not e.units:
                audit["unavailable_page"] += 1
                continue
            options = candidates(e.units)
            ban = {e.lemma[i : i + 5] for i in range(len(e.lemma) - 4)}
            target = qualified_windows(e.target_runs) - ban
            if not target:
                audit["no_eligible_target_windows"] += 1
                continue
            uw = [qualified_windows(r) - ban for r in e.unit_runs]
            scores = []
            for opt in options:
                source = set.union(*uw[opt.start : opt.end])
                scores.append(2 * len(target & source) / (len(target) + len(source)))
            best = min(
                range(len(options)),
                key=lambda i: (-scores[i], len(options[i].keys), options[i].start),
            )
            if not scores[best]:
                audit["no_positive"] += 1
                continue
            audit["witness_links"] += 1
            opt = options[best]
            sr = []
            offset = 0
            for idx in range(opt.start, opt.end):
                sr.extend((offset + i, s) for i, s in e.unit_runs[idx])
                offset += len(e.units[idx].keys)
            n, t, _ = alignment(sr, e.target_runs, e.lemma)
            if not n:
                raise ValueError("Positive training witness failed alignment")
            frame = induce_frame(e.note, e.head, e.lemma, t, n, allow)
            if frame is not None:
                frame_obs.append((e.family, e.lemma, frame))
            else:
                audit["unrepresentable_frame"] += 1
            neg = [i for i in range(len(options)) if scores[i] < scores[best]]
            if not neg:
                audit["no_strict_negative"] += 1
                continue
            if e.family != last_family:
                feature_cache.clear()
                last_family = e.family
            if e.lemma not in feature_cache:
                feature_cache[e.lemma] = feature_rows(
                    self.lex, e.head, e.lemma, e.units, options
                )
            feats, bm = feature_cache[e.lemma]
            lex = min(
                neg, key=lambda i: (-bm[i], len(options[i].keys), options[i].start)
            )
            rest = [i for i in neg if i != lex]
            chosen = [lex] + rest[:1]
            chosen += sorted(
                rest[1:],
                key=lambda i: sha256(
                    f"{e.id}|{options[i].start}|{options[i].end}".encode()
                ).digest(),
            )[:2]
            for i in chosen:
                pref.append((e.family, e.id, difference(feats[best], feats[i])))
        del feature_cache
        self.slopes = None
        if pref:
            families = defaultdict(set)
            per_link = Counter()
            for h, id_, _ in pref:
                families[h].add(id_)
                per_link[id_] += 1
            weights = [
                1 / (len(families) * len(families[h]) * per_link[id_])
                for h, id_, _ in pref
            ]
            self.slopes, fit = fit_slopes([v for _, _, v in pref], weights)
        else:
            fit = dict(iterations=0, lexical_fallback=True)
        frame_heads = defaultdict(set)
        for h, _, f in frame_obs:
            frame_heads[f].add(h)
        self.frame_freq = Counter()
        self.by_lemma = defaultdict(Counter)
        for h, lemma, f in frame_obs:
            if f == BARE or len(frame_heads[f]) >= 3:
                self.frame_freq[f] += 1
                self.by_lemma[lemma][f] += 1
        self.frame_order = {f: i for i, f in enumerate(self.frame_freq)}
        self.frame_order.setdefault(BARE, len(self.frame_order))
        self.posts = defaultdict(list)
        self.frame_lemmata = list(self.by_lemma)
        for i, lemma in enumerate(self.frame_lemmata):
            for order, bag in enumerate(terms(lemma)):
                norm = math.sqrt(sum(v * v for v in bag.values()))
                for token, count in bag.items():
                    self.posts[order, token].append((i, count / norm))
        self.literals = {
            k: palette[k]
            for f in self.frame_freq
            for k in f
            if k not in (HEAD, LEMMA, QUOTE)
        }
        self.receipt = dict(
            counts=dict(audit),
            train_heads=len(source_docs),
            preference_pairs=len(pref),
            preference_heads=len({h for h, _, _ in pref}),
            fit=fit,
            observed_representable_frames=sum(len(v) > 0 for v in frame_heads.values()),
            admitted_frames=len(self.frame_freq),
            admitted_nonbare=sum(f != BARE for f in self.frame_freq),
            admitted_frame_observations=self.frame_freq.total(),
        )

    def frame(self, lemma):
        if not self.frame_freq:
            return BARE
        similarities = Counter()
        for order, bag in enumerate(terms(lemma)):
            norm = math.sqrt(sum(x * x for x in bag.values()))
            for t, v in bag.items():
                for i, w in self.posts.get((order, t), ()):
                    similarities[i] += 0.5 * (v / norm) * w
        local = Counter()
        for i in heapq.nsmallest(
            8, range(len(self.frame_lemmata)), key=lambda i: (-similarities[i], i)
        ):
            local.update(self.by_lemma[self.frame_lemmata[i]])
        n = self.frame_freq.total()
        return min(
            self.frame_order,
            key=lambda f: (
                -(n * local[f] + 2 * self.frame_freq[f]),
                self.frame_order[f],
            ),
        )

    def write(self, head, lemma, units, arm):
        if arm not in ("learned", "exchanged", "bm25", "quote_only"):
            raise ValueError("Unknown passage writer arm")
        if not units:
            return (), dict(status="no_evidence", interval=None, frame=None, quote=None)
        options = candidates(units)
        rows, bm = feature_rows(self.lex, head, lemma, units, options)
        lexical = arm == "bm25" or self.slopes is None
        scores = bm if lexical else matrix(rows) @ self.slopes
        valid = [
            i for i, c in enumerate(options) if arm != "bm25" or c.end == c.start + 1
        ]
        selected = min(
            valid,
            key=lambda i: (-scores[i], -bm[i], len(options[i].keys), options[i].start),
        )
        c = options[selected]
        frame = self.frame(lemma) if arm in ("learned", "exchanged") else BARE
        attribution_guard = (
            HEAD in frame and bool(self.citation_markers.intersection(head))
        ) or (LEMMA in frame and bool(self.citation_markers.intersection(lemma)))
        if attribution_guard:
            frame = BARE
        out = expand(frame, head, lemma, c.keys)
        overlong = len(out) > LIMIT
        if overlong:
            frame = BARE
            out = c.keys
        return out, dict(
            status="end",
            interval=[c.start, c.end],
            frame=frame,
            quote=c.keys,
            attribution_guard=attribution_guard,
            bare=frame == BARE,
            overlong_frame=overlong,
            selection_score=float(scores[selected]),
            bm25=bm[selected],
        )
