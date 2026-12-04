"""Exact top-opening lookup over a FIT-compiled subset of Shuowen wordings."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ilm.seal_radical_reading import MODELS, Reader
from ilm.seal_radical_writer import SMOOTHING, VARIABLE, Writer, template


def compile_routes(rows):
    full = Writer(rows)
    observed = set(full.training.values())
    counts = Counter(template(r["radical"], r["gloss"]) for r in rows)
    candidates = set(observed)
    by_radical = defaultdict(list)
    for g, routes in full.slot_routes.items():
        if g in observed or len(routes) > 1:
            candidates.add(g)
        else:
            r, t = routes[0]
            by_radical[r].append((counts[t], g))
    levels = []
    for r in full.radicals:
        bucket = by_radical[r]
        frequencies = sorted({n for n, _ in bucket}, reverse=True)
        best, second = (frequencies + [0, 0])[:2]
        levels.append([best, second])
        candidates.update(g for n, g in bucket if n == best)
    edges = [[i, j] for i, r in enumerate(full.radicals) for j, t in enumerate(full.slotted)
             if t.replace(VARIABLE, r) in candidates]
    return dict(routes=edges, highest_counts=levels, retained_surfaces=len(candidates),
                full_surfaces=len(full.surfaces), full_variable_routes=len(full.slot_indices))


def verified_rows(root):
    raw = (root / "clauses.json.gz").read_bytes()
    pin = sha256(raw).hexdigest()
    if pin != json.loads((root / "fit.json").read_bytes())["files"]["clauses.json.gz"]:
        raise ValueError("Changed training clauses")
    return json.loads(gzip.decompress(raw)), pin


class Shortlist:
    def __init__(self, rows, index):
        self._rows = rows
        self._fallback = None
        counts, observed, totals = Counter(), Counter(), Counter()
        self.observed_witness, self.template_witness = {}, {}
        outputs = set()
        for row in rows:
            r, g, item = row["radical"], row["gloss"], row["id"]
            t = template(r, g)
            outputs.add(g)
            counts[t] += 1
            observed[r, t] += 1
            totals[r] += 1
            self.observed_witness.setdefault((r, t), item)
            self.template_witness.setdefault(t, item)
        self.radicals = tuple(sorted(totals))
        self.radical_index = {r: i for i, r in enumerate(self.radicals)}
        self.denominators = np.array([totals[r] + SMOOTHING for r in self.radicals])
        self.priors = {t: n/len(rows) for t,n in counts.items()}
        self.observed = observed
        slotted = sorted(t for t in counts if VARIABLE in t)
        self.slot_routes = defaultdict(list)
        rad, prior, bound = [], [], []
        for i,j in index["routes"]:
            r,t = self.radicals[i], slotted[j]
            g = t.replace(VARIABLE, r)
            outputs.add(g)
            self.slot_routes[g].append((r,t))
            rad.append(i)
            prior.append(self.priors[t])
            bound.append(g)
        self.surfaces = tuple(sorted(outputs))
        if len(outputs) != index["retained_surfaces"]:
            raise ValueError("Inconsistent retained surface inventory")
        self.index = {g:i for i,g in enumerate(self.surfaces)}
        self.route_radicals = np.array(rad, dtype=np.intp)
        self.route_prior = np.array(prior, dtype=np.float64)
        self.route_destinations = np.array([self.index[g] for g in bound], dtype=np.intp)
        self.levels = np.asarray(index["highest_counts"], dtype=np.float64) / len(rows)
        self.literal_mass = np.array([self.priors.get(g, 0.) for g in self.surfaces])
        pairs = sorted(observed)
        self.obs_radicals = np.array([self.radical_index[r] for r,t in pairs])
        self.obs_destinations = np.array([self.index[t.replace(VARIABLE,r)] for r,t in pairs])
        self.obs_counts = np.array([observed[p] for p in pairs], dtype=np.float64)

    @classmethod
    def load(cls, root=MODELS):
        rows, pin = verified_rows(Path(root) / "seal_radical_writer")
        folder = Path(root) / "seal_radical_serving"
        raw = (folder / "routes.json.gz").read_bytes()
        receipt = json.loads((folder / "index.json").read_bytes())
        if pin != receipt["clauses_sha256"] or sha256(raw).hexdigest() != receipt["routes_sha256"]:
            raise ValueError("Serving routes differ from trained clauses")
        return cls(rows, json.loads(gzip.decompress(raw)))

    def mode(self, q):
        q = np.asarray(q, dtype=np.float64)
        if (q.shape != self.denominators.shape or not np.isfinite(q).all()
                or (q < 0).any() or abs(q.sum() - 1) > 1e-8):
            raise ValueError("Expected a probability distribution over trained radicals")
        scale = q / self.denominators
        backoff = SMOOTHING * scale
        first, second = backoff * self.levels[:, 0], backoff * self.levels[:, 1]
        if np.any((first > 0) & (self.levels[:, 1] > 0) & (first == second)):
            if self._fallback is None:
                self._fallback = Writer(self._rows)
            return exhaustive_mode(self._fallback, q)
        masses = backoff.sum() * self.literal_mass
        masses += np.bincount(self.obs_destinations, self.obs_counts * scale[self.obs_radicals],
                              minlength=len(masses))
        masses += np.bincount(self.route_destinations, backoff[self.route_radicals] * self.route_prior,
                              minlength=len(masses))
        top = int(np.argmax(masses))
        gloss = self.surfaces[top]
        return dict(gloss=gloss, probability=float(masses[top]), **Writer.explain(self, gloss, q))


def exhaustive_mode(writer, q):
    masses = writer.distribution(q)
    top = int(np.argmax(masses))
    gloss = writer.surfaces[top]
    return dict(gloss=gloss, probability=float(masses[top]), **writer.explain(gloss, q))


class OpeningReader:
    def __init__(self, backend, reader):
        self.backend, self.reader = backend, reader

    @classmethod
    def load(cls, backend="compact", root=MODELS):
        from ilm.seal_gloss_ink import Ink
        from ilm.seal_radical_posterior import Eye

        if backend == "compact":
            reader = Reader(Eye.load(Path(root) / "seal_radical_eye"), Shortlist.load(root),
                            Ink.load(Path(root) / "seal_gloss_ink"))
        elif backend in ("original", "exhaustive"):
            reader = Reader.load(root)
        else:
            raise ValueError("Unknown opening backend")
        return cls(backend, reader)

    def read(self, jpeg):
        engine = self.reader
        if self.backend == "original":
            record, pixels = engine.read(jpeg)
            answer = record["arms"]["radical"]
            top_radical, q = record["radical_top1"], record["q"]
            png = pixels.get(answer["png"])
        else:
            optical = engine.eye.predict(jpeg)
            q = [optical["radicals"][r] for r in engine.writer.radicals]
            if optical["nearest_id"] is None:
                answer, top_radical, stop = dict(gloss=""), None, "abstain"
            else:
                top_radical = engine.writer.radicals[int(np.argmax(q))]
                answer = (engine.writer.mode(q) if self.backend == "compact"
                          else exhaustive_mode(engine.writer, q))
                stop = "complete"
            coverage = engine.ink.coverage(answer["gloss"])
            png = engine.ink.render(answer["gloss"]) if coverage["supported"] else None
            answer.update(stop=stop, png=sha256(png).hexdigest() if png else None,
                          missing=coverage["missing"], ambiguous=coverage["ambiguous"])
        top = sorted(zip(engine.writer.radicals, q), key=lambda p: (-p[1], p[0]))[:5]
        return dict(source=sha256(jpeg).hexdigest(), arm="radical", radical_top1=top_radical,
                    radical_top5=top, **answer), png
