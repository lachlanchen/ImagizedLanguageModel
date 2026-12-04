"""Assess frozen Shuowen groupings against both held editions after the joint seal."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from math import isclose, lcm
from zipfile import ZipFile

import numpy as np

from ilm.visual_lm.oracle_radical_counts import RadicalCounts, dictionary_radicals
from scripts import assess_visual_usage as audit
from scripts.etym import obimd_gap_data as data
from scripts.reserve_obimd_sign_pair import read_native, verify_source
from scripts.score_obimd_sign_pair import (
    FREEZE,
    RELEASE,
    SPLITS,
    authenticate,
    image_bytes,
)

ROOT = data.ROOT
OUT = ROOT / "references/evidence/obimd_radical_assessment"
DICTIONARY = ROOT / "datasets/ilm_etym/zh/shuowen.jsonl.gz"
ARMS = ("authentic", "identity", "permuted")
EXPECTED = {"dev": 803, "test": 679}
SEED = 20261208
require = audit.require


def assignment_control(mapping, frequencies):
    bins = defaultdict(list)
    for sign in mapping:
        bins[frequencies[sign].bit_length() - 1].append(sign)
    rotated = {}
    for labels in bins.values():
        ranked = sorted(
            labels, key=lambda s: sha256(("obimd-radical-v1|" + s).encode()).digest()
        )
        rotated.update(
            zip(ranked, [mapping[s] for s in ranked[1:] + ranked[:1]], strict=True)
        )
    return rotated


def audit_training(graph, bank, declared):
    """Recount support, sign metadata, assignments and denominators without fitting."""
    freq, chars, supported, all_pairs = Counter(), defaultdict(set), Counter(), set()
    for group in data.train_sequences():
        for label, char, bits in zip(
            group.labels, group.readings, group.bits, strict=True
        ):
            if label and bits is not None:
                freq[label] += 1
                if char:
                    chars[label].add(char)
        seq = group.labels
        all_pairs.update((a, b) for a, b in zip(seq, seq[1:]) if a and b)
        for k in range(1, len(seq) - 2):
            a, b = seq[k : k + 2]
            if (
                seq[k - 1]
                and seq[k + 2]
                and a in bank
                and b in bank
                and all(bits is not None for bits in group.bits[k - 1 : k + 3])
            ):
                supported[a, b] += 1
    require(
        freq == graph.frequencies and sorted(supported) == list(graph.pairs),
        "TRAIN roster mismatch",
    )
    require(
        [supported[p] for p in graph.pairs] == graph.base_counts,
        "TRAIN pair frequencies differ",
    )
    radicals = dictionary_radicals(DICTIONARY)
    mapping = {
        s: radicals[c]
        for s, readings in chars.items()
        if len(readings) == 1
        for c in readings
        if c in radicals
    }
    control = assignment_control(mapping, freq)
    require(
        graph.maps == {"authentic": mapping, "permuted": control, "identity": {}},
        "Grouping mismatch",
    )
    fit = dict(
        pairs=len(supported),
        occurrences=supported.total(),
        covered_labels=len(mapping),
        covered_occurrences=sum(freq[s] for s in mapping),
        distinct_radicals=len(set(mapping.values())),
        visible_sign_occurrences=freq.total(),
        changed_assignments=sum(mapping[s] != control[s] for s in mapping),
    )
    require(fit == declared, "Frozen training summary differs")
    for table in graph.counts:
        counts = Counter()
        for values in table.values():
            counts.update(values)
        require(
            [counts[j] for j in range(len(supported))] == graph.base_counts
            and len(counts) == len(supported),
            "Context counts lose training observations",
        )
    fit.update(
        train_labels=len(freq),
        all_train_bigrams=len(all_pairs),
        changed_label_occurrences=sum(
            freq[s] for s in mapping if mapping[s] != control[s]
        ),
    )
    return fit, all_pairs


class Replay:
    """Exact rational arithmetic for the sparse count mixture, independent of smooth/predict."""

    def __init__(self, graph):
        self.graph = graph
        self.index = {p: i for i, p in enumerate(graph.pairs)}
        self.base_winner = max(
            range(len(graph.pairs)), key=graph.base_counts.__getitem__
        )
        self.total = sum(graph.base_counts)
        self.pool = {}
        for arm, radical in graph.maps.items():
            sides = [defaultdict(Counter), defaultdict(Counter)]
            for side in range(2):
                for (label,), values in graph.counts[side].items():
                    if label in radical:
                        sides[side][radical[label]].update(values)
            self.pool[arm] = sides

    def score(self, arm, flanks, labels):
        graph = self.graph
        pick = self.index[tuple(labels)]
        joint = graph.counts[2].get(tuple(flanks), {})
        jden = sum(joint.values()) + 8
        terms = [(Fraction(1, jden), joint)]
        global_weight = Fraction(0)
        active = []
        for side, label in enumerate(flanks):
            exact = graph.counts[side].get((label,), {})
            grouped = self.pool[arm][side].get(graph.maps[arm].get(label), {})
            active.append(bool(grouped))
            eden, rden = sum(exact.values()) + 8, sum(grouped.values()) + 8
            terms.extend(
                [
                    (Fraction(4, jden * eden), exact),
                    (Fraction(32, jden * eden * rden), grouped),
                ]
            )
            global_weight += Fraction(256, self.total * jden * eden * rden)

        # Untouched pairs have only a nonnegative multiple of global frequency.
        # The first global maximizer and all touched indices suffice for strict
        # improvement and lexicographic tie resolution.
        den = lcm(global_weight.denominator, *(w.denominator for w, _ in terms))
        base = int(global_weight * den)
        extra = Counter({self.base_winner: 0, pick: 0})
        for w, table in terms:
            scale = int(w * den)
            for j, count in table.items():
                extra[j] += scale * count

        def numerator(j):
            return base * graph.base_counts[j] + extra[j]

        best = max(extra, key=lambda j: (numerator(j), -j))
        return (
            graph.pairs[best],
            numerator(best) == numerator(pick),
            numerator(pick) / den,
            active,
        )


def check_pixels(raw, labels, bank):
    cells = read_native(raw)
    require(
        len(labels) == 2
        and all(s in bank for s in labels)
        and cells == [("ink", bank[s]) for s in labels],
        "Graph answer pixels disagree with label exemplars",
    )


def verify_graphs(freeze_sha):
    # This authenticates the external SHA, both cohorts, FIT exemplars, model,
    # bindings, source rosters and PNG archives without opening references.
    cohorts, bank = authenticate(freeze_sha)
    seal = data.read_json(FREEZE)
    require(
        {"radical_counts.json.gz", "graph_fit.json"} <= seal["files"].keys(),
        "Unbound graph counts",
    )
    for dep in (
        DICTIONARY,
        ROOT / "ilm/visual_lm/oracle_radical_counts.py",
        ROOT / "references/oracle_inscription_release_protocol.md",
    ):
        require(
            seal["bindings"].get(str(dep.relative_to(ROOT))) == data.file_hash(dep),
            "Unbound graph input",
        )
    table = RadicalCounts.load(RELEASE / "radical_counts.json.gz")
    fit, all_pairs = audit_training(
        table, bank, data.read_json(RELEASE / "graph_fit.json")
    )
    replay = Replay(table)
    records = {}
    for split, prefix in SPLITS.items():
        baseline = cohorts[split]
        frozen = data.read_json(RELEASE / (prefix + "graph.json"))["cases"]
        require(len(frozen) == len(baseline) == EXPECTED[split], "Missing graph cases")
        rows = []
        with ZipFile(RELEASE / (prefix + "pixels.zip")) as archive:
            for c, graph_row in zip(baseline, frozen, strict=True):
                require(
                    c["id"] == graph_row["id"] and set(graph_row["arms"]) == set(ARMS),
                    "Graph order or arms differ",
                )
                k, visible = c["mask"], graph_row["visible"]
                cells = verify_source(image_bytes(archive, c["source"]), c["length"], k)
                require(
                    len(cells) == len(visible)
                    and all(
                        (s in bank if kind == "ink" else s is None)
                        for (kind, _), s in zip(cells, visible, strict=True)
                    ),
                    "Broken optical alignment",
                )
                flanks = (visible[k - 1], visible[k + 2])
                arms = {}
                for arm in ARMS:
                    q = graph_row["arms"][arm]
                    check_pixels(image_bytes(archive, q["png"]), q["labels"], bank)
                    best, optimal, prob, active = replay.score(arm, flanks, q["labels"])
                    require(
                        isclose(prob, q["probability"], rel_tol=2e-12, abs_tol=0.0),
                        "Frozen graph probability mismatch",
                    )
                    # Score the frozen labels even if a rounded tie differs
                    # from the exact-arithmetic lexicographic winner.
                    arms[arm] = dict(
                        labels=q["labels"],
                        png=q["png"],
                        radical_pool_active=active,
                        rational_winner=best,
                        rational_maximum=optimal,
                        rational_lexical_match=tuple(q["labels"]) == best,
                    )
                row = {
                    s: c[s]
                    for s in (
                        "id",
                        "piece",
                        "component",
                        "group",
                        "length",
                        "mask",
                        "source",
                    )
                }
                rows.append(
                    dict(
                        row,
                        optical_flanks=flanks,
                        optical_radicals=[
                            table.maps["authentic"].get(s) for s in flanks
                        ],
                        permuted_radicals=[
                            table.maps["permuted"].get(s) for s in flanks
                        ],
                        arms=arms,
                    )
                )
        records[split] = rows
    return records, fit, all_pairs, replay, bank


def attach(row, ref, all_pairs, replay, bank):
    k = row["mask"]
    targets = tuple(ref.targets)
    require(
        row["id"] == ref.id
        and k == ref.mask_start
        and row["length"] == len(ref.labels)
        and targets == tuple(ref.labels[k : k + 2])
        and len(targets) == 2
        and all(targets)
        and len(ref.target_bits) == 2
        and all(len(x) == 512 and any(x) for x in ref.target_bits),
        "Reference join differs",
    )
    annotated = (ref.labels[k - 1], ref.labels[k + 2])
    row.update(
        targets=targets,
        target_ink_sha256=[sha256(b).hexdigest() for b in ref.target_bits],
        seen_in_graph=targets in replay.index,
        seen_in_train=targets in all_pairs,
        oov_signs=sum(s not in bank for s in targets),
        edition_flanks=annotated,
        edition_radicals=[replay.graph.maps["authentic"].get(s) for s in annotated],
    )
    for values in row["arms"].values():
        labels = tuple(values["labels"])
        values["correct"] = labels == targets
        values["signs_correct"] = [a == b for a, b in zip(labels, targets, strict=True)]
        values["same_original_crop"] = [
            bank[s] == bits for s, bits in zip(labels, ref.target_bits, strict=True)
        ]
        require(
            row["seen_in_graph"] or not values["correct"],
            "Exact success outside graph support",
        )


def compare(rows, a, b):
    counts = Counter(dict(gains=0, losses=0, common=0, neither=0))
    by_piece = defaultdict(list)
    for r in rows:
        x, y = (r["arms"][arm]["correct"] for arm in (a, b))
        counts[("neither", "losses", "gains", "common")[2 * int(x) + int(y)]] += 1
        by_piece[r["piece"]].append(int(x) - int(y))
    result = dict(
        counts=counts, groups=len(rows), pieces=len(by_piece), delta=None, interval=None
    )
    if by_piece:
        diffs = np.array(
            [np.mean(by_piece[s]) for s in sorted(by_piece, key=str.encode)]
        )
        rng = np.random.Generator(np.random.PCG64(SEED))
        draws = np.concatenate(
            [
                diffs[rng.integers(len(diffs), size=(100, len(diffs)))].mean(axis=1)
                for _ in range(100)
            ]
        )
        result.update(
            delta=float(diffs.mean()),
            interval=np.percentile(draws, [2.5, 97.5]).tolist(),
        )
    return result


def summarize(rows):
    pieces = defaultdict(list)
    for row in rows:
        pieces[row["piece"]].append(row)
    arms = {}
    for a in ARMS:
        v = [r["arms"][a] for r in rows]
        hits = sum(z["correct"] for z in v)
        arms[a] = dict(
            exact=hits,
            signs=[sum(z["signs_correct"][k] for z in v) for k in range(2)],
            exact_original_pixels=sum(all(z["same_original_crop"]) for z in v),
            rational_nonmaxima=sum(not z["rational_maximum"] for z in v),
            rational_tie_order_only=sum(
                z["rational_maximum"] and not z["rational_lexical_match"] for z in v
            ),
            piece_mean=float(
                np.mean(
                    [
                        np.mean([r["arms"][a]["correct"] for r in group])
                        for group in pieces.values()
                    ]
                )
            )
            if rows
            else None,
        )
    return dict(
        groups=len(rows),
        pieces=len(pieces),
        arms=arms,
        paired={
            f"{a}-{b}": compare(rows, a, b)
            for a, b in (
                ("authentic", "identity"),
                ("authentic", "permuted"),
                ("permuted", "identity"),
            )
        },
    )


def pattern(two):
    return ("neither", "right_only", "left_only", "both")[
        int(bool(two[0])) * 2 + int(bool(two[1]))
    ]


def coverage(rows, flags):
    c = Counter(pattern(flags(r)) for r in rows)
    return {p: c[p] for p in ("neither", "right_only", "left_only", "both")}


def output(split, rows, out):
    strata = {}
    for key in ("seen_in_graph", "seen_in_train"):
        strata[key] = {
            str(v).lower(): summarize([r for r in rows if r[key] == v])
            for v in (True, False)
        }
    strata["optical_radicals"] = {
        p: summarize([r for r in rows if pattern(r["optical_radicals"]) == p])
        for p in ("neither", "right_only", "left_only", "both")
    }
    cov = {
        k: coverage(rows, lambda r: r[k])
        for k in ("optical_radicals", "edition_radicals")
    }
    cov["reassigned_optical_flanks"] = coverage(
        rows,
        lambda r: [
            a != b
            for a, b in zip(r["optical_radicals"], r["permuted_radicals"], strict=True)
        ],
    )
    for arm in ARMS:
        cov[arm + "_pool_active"] = coverage(
            rows, lambda r: r["arms"][arm]["radical_pool_active"]
        )
    piece = defaultdict(Counter)
    for r in rows:
        cnt = piece[r["piece"]]
        cnt["groups"] += 1
        for arm in ARMS:
            cnt[arm] += int(r["arms"][arm]["correct"])
    ledger = out / (split + ".rows.jsonl.gz")
    audit.save(
        ledger, gzip.compress(b"".join(data.compact(r) + b"\n" for r in rows), mtime=0)
    )
    per_piece = out / (split + ".pieces.json")
    piece_rows = []
    for label, cnt in sorted(piece.items(), key=lambda kv: kv[0].encode()):
        rates = {arm: cnt[arm] / cnt["groups"] for arm in ARMS}
        piece_rows.append(
            dict(
                piece=label,
                groups=cnt["groups"],
                hits={arm: cnt[arm] for arm in ARMS},
                rates=rates,
                paired_delta={
                    f"{a}-{b}": (cnt[a] - cnt[b]) / cnt["groups"]
                    for a, b in (
                        ("authentic", "identity"),
                        ("authentic", "permuted"),
                        ("permuted", "identity"),
                    )
                },
            )
        )
    audit.save(per_piece, audit.encode(piece_rows))
    return dict(
        overall=summarize(rows),
        strata=strata,
        flank_coverage=cov,
        oov={str(k): sum(r["oov_signs"] == k for r in rows) for k in range(3)},
        verified_pair_pngs=len(rows) * len(ARMS),
        files={p.name: data.file_hash(p) for p in (ledger, per_piece)},
    )


def score(freeze_sha, out=OUT):
    records, fit, all_pairs, replay, bank = verify_graphs(freeze_sha)
    result = dict(
        freeze_sha256=freeze_sha, training=fit, draws=10000, seed=SEED, cohorts={}
    )
    for split, rows in records.items():
        refs = data.references(split, freeze_path=FREEZE, freeze_sha256=freeze_sha)
        for r, ref in zip(rows, refs, strict=True):
            attach(r, ref, all_pairs, replay, bank)
        result["cohorts"][split] = output(split, rows, out)
    audit.save(out / "result.json", audit.encode(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    results = score(args.freeze_sha256)
    for split, study in results["cohorts"].items():
        print(split, study["overall"])
