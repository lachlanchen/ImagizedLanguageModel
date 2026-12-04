"""Recount physical opening probabilities on the first sixteen registered FIT inputs."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF

import numpy as np
from PIL import Image

from ilm.shuowen_context_reader import Model
from scripts.etym import shuowen_usage_data as data


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/shuowen_context_reader"
MODES = ("ordered", "image", "bag", "exchanged", "context")
U = 256**1024
TAIL = Fraction(1, 1024 * U)
EMP = Fraction(1023, 1024)


def sha(raw):
    return sha256(raw).hexdigest()


def physical(png):
    with Image.open(BytesIO(png)) as im:
        assert im.mode == "L" and im.height == 32 and im.width % 32 == 0
        cells = np.asarray(im).reshape(32, -1, 32).transpose(1, 0, 2)
        return [(255 - cell).tobytes() for cell in cells]


def quote(png):
    return [None if c == bytes([128]) * 1024 else sha(c) for c in physical(png)]


@lru_cache(maxsize=8192)
def bits(probability):
    if not probability:
        return math.inf
    with localcontext() as ctx:
        ctx.prec = 54
        return float((Decimal(probability.denominator).ln() - Decimal(probability.numerator).ln())
                     / Decimal(2).ln())


def glyph_bits(p):
    return bits(EMP * Fraction(float(p)) + TAIL)


class Counts:
    """Dense count rows and direct per-occurrence convex mixtures."""
    def __init__(self, raw):
        self.lengths = dict(raw["lengths"])
        self.n = sum(self.lengths.values())
        self.keys = sorted(raw["readings"])
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.readings = raw["readings"]
        self.radicals = sorted(raw["radicals"])
        self.features = raw["features"]
        raw_rows = np.zeros((len(self.radicals), 4, len(self.keys)))
        for r, name in enumerate(self.radicals):
            for j, obs in enumerate(raw["radicals"][name]):
                for key, count in obs.items():
                    raw_rows[r, j, self.index[key]] = count
        pooled = raw_rows.sum(axis=0)
        all_positions = pooled.sum(axis=0)
        pooled[pooled.sum(axis=1) == 0] = all_positions
        global_law = pooled / pooled.sum(axis=1)[:, None]
        totals = raw_rows.sum(axis=2)
        self.conditionals = (raw_rows + 8 * global_law) / (totals[:, :, None] + 8)
        self.global_law = global_law
        self.floor = []
        for j, probs in enumerate(global_law):
            maximum_feature_total = 0
            for buckets in self.features.values():
                for key in buckets[j]:
                    assert probs[self.index[key]] > 0
                maximum_feature_total = max(maximum_feature_total, sum(buckets[j].values()))
            minimum = Fraction(int(pooled[j][pooled[j] > 0].min()), int(pooled[j].sum()))
            self.floor.append(minimum * Fraction(8, int(totals[:, j].max()) + 8)
                              * Fraction(4, maximum_feature_total + 4))

    def length(self, n):
        return (self.lengths.get(n, 0) + Fraction(1, 2**n)) / (self.n + 1) if n > 0 else Fraction()

    def law(self, state):
        base = self.global_law
        if state["q"] is not None:
            base = np.einsum("r,rjk->jk", state["q"], self.conditionals, optimize=False)
        cells = state["context_keys"]
        if not cells or len(cells) == 1:
            return base
        mask = cells.index(None)
        cues = []
        for pos, key in enumerate(cells):
            if key is None:
                continue
            cues.append(key)
            if state["mode"] != "bag":
                cues.append(f"{max(-4, min(4, pos-mask))}/{key}")
        mixed = np.zeros_like(base)
        for key in cues:  # Repeated observations each get a vote.
            observations = self.features.get(key)
            if observations is None:
                mixed += base
                continue
            for j, obs in enumerate(observations):
                values = 4 * base[j]
                for target, value in obs.items():
                    values[self.index[target]] += value
                mixed[j] += values / (sum(obs.values()) + 4)
        return mixed / len(cues)

    def details(self, law, keys):
        lp = bits(self.length(len(keys)))
        masses = [law[min(i, 3), self.index[k]] if k in self.index else 0. for i, k in enumerate(keys)]
        glyphs = list(map(glyph_bits, masses))
        return lp, glyphs, math.fsum([lp, *glyphs]), masses

    def optimum(self, law):
        choices = [min(range(len(self.keys)), key=lambda k: (-row[k], self.keys[k])) for row in law]
        costs = [(self.details(law, [self.keys[choices[min(i, 3)]] for i in range(n)])[2], n)
                 for n in range(1, max(self.lengths) + 1)]
        cost, n = min(costs)
        keys = [self.keys[choices[min(i, 3)]] for i in range(n)]
        return keys, "".join(min(self.readings[k]) for k in keys) + "也", cost


def delta(matrix):
    return math.fsum((matrix[0][1], matrix[1][0], -matrix[0][0], -matrix[1][1]))


def check_native_mode(model, reference, state, law):
    keys, text, cost = reference.optimum(law)
    answer = model.free(state)
    assert (answer["body_keys"], answer["gloss"], answer["stop"]) == (keys, text, "complete")
    assert abs(answer["bits"] - cost) < 1e-10 and [sha(c) for c in physical(answer["png"])] == [
        *keys, model.ink.keys["也"]]
    assert answer["png"] == model.ink.render(text)
    return sha(answer["png"])


def reverse_cells(png):
    cells = physical(png)[::-1]
    a = np.concatenate([255 - np.frombuffer(c, np.uint8).reshape(32, 32) for c in cells], axis=1)
    stream = BytesIO()
    Image.fromarray(a).save(stream, format="PNG")
    return stream.getvalue()


def run(fit_pin):
    assert len(os.sched_getaffinity(0)) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    fit_raw = (MODEL / "fit.json").read_bytes()
    assert sha(fit_raw) == fit_pin
    receipt = json.loads(fit_raw)
    runtime_pin = "7bca38a912a7abf2c015aa8b9b8c1438ebf7cd32f01dce6fa2a8c1f8e629e7ab"
    assert sha((ROOT / "ilm/shuowen_context_reader.py").read_bytes()) == runtime_pin
    assert receipt["files"]["counts.json.gz"] == "062db7386c8ba9b081806915b6d8cacaf3e96c2bc492fe19259d0849c12ef65c"
    buf = (MODEL / "counts.json.gz").read_bytes()
    assert sha(buf) == receipt["files"]["counts.json.gz"]
    counts = Counts(json.loads(gzip.decompress(buf)))
    model = Model.load(MODEL)
    assert counts.keys == model.keys and counts.radicals == model.radicals
    rows = list(islice(data.train(), 16))
    assert len(rows) == len({row["id"] for row in rows}) == 16
    bodies = []
    for i, row in enumerate(rows):
        assert row["split"] == "fit" and row["ordinal"] == i
        assert sha(row["jpeg"]) == row["source"] and sha(row["context_png"]) == row["context"]
        assert quote(row["context_png"]).count(None) == 1
        target = [sha(cell) for cell in physical(model.ink.render(row["gloss"]))]
        assert target == [model.ink.keys[c] for c in row["gloss"]] and row["gloss"][-1] == "也"
        bodies.append(target[:-1])

    cap = max(counts.lengths)
    assert sum(counts.length(n) for n in range(1, cap+1)) + Fraction(1, 2**cap * (counts.n+1)) == 1
    assert U * TAIL + EMP == 1 and bits(TAIL) == 8202
    assert counts.length(cap+1) < counts.length(cap)
    novel = bytes([173]) * 1024
    unseen = sha(novel)
    assert unseen not in counts.index
    statistics = Counter()
    cases, pairs = [], []
    position = None
    for i in range(0, len(rows), 2):
        pair = {}
        for mode in MODES:
            raw_cost, residual, supported, appended = [], [], [], []
            for s in (i, i+1):
                row = rows[s]
                png = rows[s ^ 1]["context_png"] if mode == "exchanged" else row["context_png"]
                state = model.features(row["jpeg"], png, mode)
                assert state["context_keys"] == ([] if mode == "image" else quote(png))
                law = counts.law(state)
                err = float(abs(model._empirical(state) - law).max())
                norm = float(abs(law.sum(axis=1) - 1).max())
                assert err < 1e-12 and norm < 1e-12
                assert np.array_equal(law > 0, counts.global_law > 0)
                assert all(p[p > 0].min() >= float(floor)*(1-1e-12) for p, floor in zip(law, counts.floor))
                statistics["max_law_error"] = max(statistics["max_law_error"], err)
                statistics["max_normalization_error"] = max(statistics["max_normalization_error"], norm)
                output = check_native_mode(model, counts, state, law)
                cases.append(dict(id=row["id"], source=row["source"], quote=sha(png), mode=mode, free_png=output))
                costs, stripped, empirical, extended = [], [], [], []
                for j in (i, i+1):
                    keys = bodies[j]
                    lp, tile, cost, mass = counts.details(law, keys)
                    official = model.score_details(state, keys)
                    err = max(abs(official["bits"]-cost), abs(official["length_bits"]-lp),
                              *(abs(x-y) for x,y in zip(official["glyph_bits"], tile, strict=True)))
                    assert err < 1e-9
                    statistics["max_bits_error"] = max(statistics["max_bits_error"], err)
                    statistics["off_support_cells_scored"] += sum(float(p) == 0 for p in mass)
                    costs.append(official["bits"])
                    stripped.append(math.fsum(k for k, p in zip(official["glyph_bits"], mass) if p > 0))
                    empirical.append(math.fsum(-math.log2(p) for p in mass if p > 0))
                    extra = 1 + j - i
                    changed = model.score_details(state, keys + [novel]*extra)
                    assert changed["glyph_bits"][-extra:] == [8202.]*extra
                    predicted_offset = 8202*extra + bits(counts.length(len(keys) + extra))-lp
                    assert abs(changed["bits"] - cost - predicted_offset) < 1e-9
                    extended.append(changed["bits"])
                raw_cost.append(costs)
                residual.append(stripped)
                supported.append(empirical)
                appended.append(extended)
                if mode == "ordered" and position is None:
                    reversed_png = reverse_cells(png)
                    revstate = model.features(row["jpeg"], reversed_png, "ordered")
                    original = model.score(state, bodies[s])
                    reversed_cost = model.score(revstate, bodies[s])
                    bag = model.features(row["jpeg"], png, "bag")
                    bagrev = model.features(row["jpeg"], reversed_png, "bag")
                    bag_delta = model.score(bag, bodies[s])-model.score(bagrev, bodies[s])
                    assert abs(bag_delta) < 1e-9
                    assert abs(reversed_cost-counts.details(counts.law(revstate), bodies[s])[2]) < 1e-9
                    if abs(reversed_cost-original) > 1e-9:
                        position = dict(id=row["id"], source=row["source"], quote=row["context"],
                                        target_keys=bodies[s], original_bits=original, reversed_bits=reversed_cost,
                                        reversed_quote=sha(reversed_png), bag_reversal_difference_bits=bag_delta)
                if i == 0 and s == 0:
                    long = model.score_details(state, [novel]*(cap+3))
                    assert long["glyph_bits"] == [8202.]*(cap+3) and math.isinf(model.score(state, []))
                    assert abs(long["bits"] - bits(counts.length(cap+3)) - 8202*(cap+3)) < 1e-9
            margin = delta(raw_cost)
            pair[mode] = dict(crossed_minus_matched_bits=margin, native_four_costs=raw_cost,
                              supported_glyph_margin=delta(residual), empirical_only_margin=delta(supported),
                              appended_novel_margin=delta(appended))
            for alt in (delta(residual), delta(supported), delta(appended)):
                assert abs(margin-alt) < 1e-9
                statistics["max_margin_drift"] = max(statistics["max_margin_drift"], abs(margin-alt))
        pairs.append(dict(ids=[rows[i]["id"], rows[i+1]["id"]], arms=pair))
    log_corrections = [-8202 - math.log2(float(EMP*f))-math.log2(math.log(2)) for f in counts.floor]
    pair_terms = max(len(bodies[i])+len(bodies[i+1]) for i in range(0,16,2))
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    return dict(fit_sha256=fit_pin, fit_sources=16, length_counts=counts.lengths,
                aliases=sum(len(cs)>1 for cs in counts.readings.values()),
                fitted_physical_keys=len(counts.keys), unknown_tile_bits=8202, infinity_normalizers_exact=True,
                min_supported_probability_per_bucket=[str(p) for p in counts.floor],
                log2_upper_bound_per_tile_correction_bits=log_corrections,
                log2_upper_bound_pair_correction_bits=max(log_corrections)+math.log2(pair_terms),
                longest_pair_total_body_tiles=pair_terms, position_example=position, checks=dict(statistics),
                per_state=cases, pairs=pairs, cpu=sorted(os.sched_getaffinity(0)),
                process_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                cgroup={k:(group/k).read_text().strip() for k in ("memory.max","memory.peak","memory.swap.max","memory.swap.peak","cpu.max")},
                source_sha256={p:sha((ROOT/p).read_bytes()) for p in (
                    "scripts/audit_shuowen_context_fit.py","ilm/shuowen_context_reader.py","scripts/etym/shuowen_usage_data.py",
                    "references/shuowen_context_fit_audit_protocol.md","formal/ilm_theory/IlmTheory/ContextAssignment.lean")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.fit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
