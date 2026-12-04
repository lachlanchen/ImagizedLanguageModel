"""Verify exact-match and entropy bounds from the signed anonymous count tables."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isclose, log2, prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "references/evidence/seal_radical_ceiling/counts.json"
COUNTS_SHA = "d287eea284241a3603b467e5ee4c102110e5d678f70b7c810ee4383474f3a3c3"


def grouped(rows):
    counts = Counter()
    for radical, wording, count in rows:
        if (any(type(i) is not int for i in (radical, wording, count))
                or min(radical, wording) < 0 or count <= 0 or (radical, wording) in counts):
            raise ValueError("Expected one positive integer per anonymous pair")
        counts[radical, wording] = count
    if not counts:
        raise ValueError("No observations")
    return counts


def power_product(counts):
    return prod(n ** n for n in counts)


def bits_per_observation(ratio, n):
    with localcontext() as ctx:
        ctx.prec = 60
        return (Decimal(ratio.numerator).ln() - Decimal(ratio.denominator).ln()) / (n * Decimal(2).ln())


def summarize(counts):
    cells = defaultdict(dict)
    words = Counter()
    for (r, g), count in counts.items():
        cells[r][g] = count
        words[g] += count
    radicals = {r: sum(row.values()) for r, row in cells.items()}
    n = sum(radicals.values())
    top = {r: max(row.values()) for r, row in cells.items()}
    modes = {r: sorted(g for g in row if row[g] == top[r]) for r, row in cells.items()}
    decoder = {r: winners[0] for r, winners in modes.items()}
    ceiling = sum(top.values())
    attained = sum(count for (r, g), count in counts.items() if decoder[r] == g)
    assert attained == ceiling

    # These rational numbers equal 2^(N times bits/observation).
    word_product = power_product(words.values())
    radical_product = power_product(radicals.values())
    cell_product = power_product(counts.values())
    marginal = Fraction(n ** n, word_product)
    conditional = Fraction(radical_product, cell_product)
    information = Fraction(n ** n * cell_product, radical_product * word_product)
    assert 1 <= conditional <= marginal and information >= 1 and conditional * information == marginal
    exact_logs = [bits_per_observation(ratio, n) for ratio in (marginal, conditional, information)]

    # Independently average surprisal and pointwise mutual information by cell.
    direct = [
        fsum(v * log2(n / words[g]) for (r, g), v in counts.items()) / n,
        fsum(v * log2(radicals[r] / v) for (r, g), v in counts.items()) / n,
        fsum(v * log2((n * v) / (radicals[r] * words[g])) for (r, g), v in counts.items()) / n,
    ]
    assert all(isclose(float(h), value, rel_tol=1e-14, abs_tol=1e-14)
               for h, value in zip(exact_logs, direct))
    serial = json.dumps(sorted(decoder.items()), separators=(",", ":")).encode()
    return dict(observations=n, distinct_radicals=len(cells), distinct_glosses=len(words),
                nonzero_cells=len(counts), correct_constant=max(words.values()),
                correct_radical_ceiling=ceiling, forced_errors=n - ceiling,
                tied_modal_rows=sum(len(s) > 1 for s in modes.values()),
                single_observation_rows=sum(v == 1 for v in radicals.values()),
                attained_by_least_id=True, mode_table_sha256=sha256(serial).hexdigest(),
                marginal_bits=str(exact_logs[0]), conditional_bits=str(exact_logs[1]),
                information_bits=str(exact_logs[2]), exact_product_identity=True)


def run():
    raw = COUNTS.read_bytes()
    if sha256(raw).hexdigest() != COUNTS_SHA:
        raise ValueError("Different anonymous count projection")
    data = json.loads(raw)
    assert data["fields"] == ["radical_id", "wording_id", "count"]
    assert set(data["splits"]) == {"dev", "test"}
    matrices = {name: grouped(triples) for name, triples in data["splits"].items()}
    result = {name: summarize(matrix) for name, matrix in matrices.items()}
    pooled = summarize(matrices["dev"] + matrices["test"])
    separate = sum(row["correct_radical_ceiling"] for row in result.values())
    assert pooled["correct_radical_ceiling"] <= separate
    return dict(counts_sha256=COUNTS_SHA, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                splits=result, single_rule_on_pooled_counts=pooled,
                pooled_hits_lost_relative_to_split_specific_modes=separate - pooled["correct_radical_ceiling"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    encoded = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if options.output:
        options.output.write_text(encoded)
    else:
        print(encoded, end="")
