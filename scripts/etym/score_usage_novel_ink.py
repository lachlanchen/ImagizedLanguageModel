"""Post-freeze DEV join for the frozen visual feature permutation."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from scripts.etym import prepare_kaikki_chinese_senses as data

ROOT = data.ROOT
OUT = ROOT / "references/evidence/visual_usage_novel_ink"
PRIMARY = ROOT / "references/evidence/visual_usage_writer"
sha = data.native.hashfile


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def choice(values):
    return max(range(len(values)), key=values.__getitem__)


def interval(sums, counts):
    rng = np.random.Generator(np.random.PCG64(47103))
    sums = np.asarray(sums, dtype=float)
    counts = np.asarray(counts, dtype=float)
    draws = rng.integers(len(sums), size=(10000, len(sums)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def summary(rows, eligible_only=False):
    if not rows:
        return dict(heads=0, queries=0)
    groups = [
        [v for v in r["examples"] if v["eligible"] or not eligible_only] for r in rows
    ]
    groups = [vs for vs in groups if vs]
    if not groups:
        return dict(heads=0, queries=0)
    qs = [v for vs in groups for v in vs]
    diffs = [v["attached_real"] - v["attached_permuted"] for v in qs]
    return dict(
        heads=len(groups),
        queries=len(qs),
        real_mean=math.fsum(v["attached_real"] for v in qs) / len(qs),
        permuted_mean=math.fsum(v["attached_permuted"] for v in qs) / len(qs),
        real_minus_permuted=math.fsum(diffs) / len(qs),
        paired_ci95=interval(
            [
                math.fsum(v["attached_real"] - v["attached_permuted"] for v in vs)
                for vs in groups
            ],
            [len(vs) for vs in groups],
        ),
        real_higher=sum(x > 0 for x in diffs),
        equal=diffs.count(0),
        permuted_higher=sum(x < 0 for x in diffs),
        calibrated_decision_changed=sum(
            v["real_choice"] != v["permuted_choice"] for v in qs
        ),
    )


def heads(rows):
    if not rows:
        return dict(heads=0)
    transitions = Counter()
    for r in rows:
        a = r["real_both"]
        b = r["permuted_both"]
        transitions[
            "both"
            if a and b
            else "real_only"
            if a
            else "permuted_only"
            if b
            else "neither"
        ] += 1
    diffs = [r["D_real"] - r["D_permuted"] for r in rows]
    return dict(
        heads=len(rows),
        real_both=sum(r["real_both"] for r in rows),
        permuted_both=sum(r["permuted_both"] for r in rows),
        transitions={
            k: transitions[k] for k in ("both", "real_only", "permuted_only", "neither")
        },
        mean_D_real=math.fsum(r["D_real"] for r in rows) / len(rows),
        mean_D_permuted=math.fsum(r["D_permuted"] for r in rows) / len(rows),
        mean_D_difference=math.fsum(diffs) / len(rows),
        D_difference_ci95=interval(diffs, [1] * len(rows)),
    )


def join(case, ref):
    verify(
        case["id"] == ref["id"] and sorted(ref["targets"]) == [0, 1],
        "Reference mismatch",
    )
    ex = []
    for v, t in zip(case["examples"], ref["targets"], strict=True):
        d = dict(id=v["id"], target=t, eligible=bool(v["changed_example_positions"]))
        for label in ("real", "permuted"):
            scores = v["conditional_" + label]
            d["attached_" + label] = scores[t]
            d["margin_" + label] = scores[t] - scores[1 - t]
            d[label + "_choice"] = choice(
                [x - y for x, y in zip(scores, case["head_only"], strict=True)]
            )
        if not d["eligible"]:
            verify(
                v["conditional_real"] == v["conditional_permuted"],
                "Unaffected scores moved",
            )
        ex.append(d)
    result = dict(
        id=case["id"], examples=ex, eligible_queries=sum(v["eligible"] for v in ex)
    )
    for label in ("real", "permuted"):
        result["D_" + label] = math.fsum(v["margin_" + label] for v in ex) / 2
        result[label + "_both"] = all(v[label + "_choice"] == v["target"] for v in ex)
    return result


def score(secondary_sha, primary_sha):
    verify(
        sha(OUT / "freeze.json") == secondary_sha
        and sha(PRIMARY / "freeze.json") == primary_sha,
        "Wrong external freeze SHA",
    )
    secondary = json.loads((OUT / "freeze.json").read_bytes())
    primary = json.loads((PRIMARY / "freeze.json").read_bytes())
    for folder, files in (
        (OUT, secondary["freeze_files"]),
        (PRIMARY, primary["files"]),
    ):
        for p, h in files.items():
            verify(sha(folder / p) == h, f"Changed {p}")
    verify(
        sha(data.RECEIPT)
        == secondary["preparation_sha256"]
        == primary["bindings"][str(data.RECEIPT.relative_to(ROOT))],
        "Mismatched source registration",
    )
    cases = list(data.native.read_rows(OUT / "likelihoods.jsonl.gz"))
    verify(primary["heads"] == len(cases) == secondary["heads"], "Incomplete roster")
    rows = [join(c, r) for c, r in zip(cases, data.dev_refs(), strict=True)]
    eligible = [r for r in rows if r["eligible_queries"]]
    shape_map = json.loads((OUT / "permutation.json").read_bytes())
    usage = Counter(v["eligible_queries"] for v in rows)
    data.native.write_gzip(OUT / "paired.jsonl.gz", (data.native.line(r) for r in rows))
    report = dict(
        primary_sha256=primary_sha,
        secondary_sha256=secondary_sha,
        code_sha256=sha(Path(__file__)),
        paired_sha256=sha(OUT / "paired.jsonl.gz"),
        dev_references_sha256=sha(data.PUBLIC / "dev.references.jsonl.gz"),
        coverage=dict(
            heads=len(rows),
            queries=2 * len(rows),
            eligible_queries=sum(r["eligible_queries"] for r in rows),
            unseen_example_shapes=len(shape_map),
            changed_shapes=sum(s["optics_differ"] for s in shape_map.values()),
            changed_positions=sum(
                s["positions"] for s in shape_map.values() if s["optics_differ"]
            ),
            changed_positions_also_in_head=sum(
                e["changed_positions_also_in_head"]
                for c in cases
                for e in c["examples"]
            ),
            heads_by_eligible_queries={i: usage[i] for i in range(3)},
        ),
        attached_logp_all=summary(rows),
        attached_logp_eligible=summary(rows, True),
        all_heads=heads(rows),
        any_eligible_heads=heads(eligible),
        both_eligible_heads=heads([r for r in rows if r["eligible_queries"] == 2]),
        unaffected_heads=heads([r for r in rows if not r["eligible_queries"]]),
    )
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secondary-sha256", required=True)
    parser.add_argument("--primary-sha256", required=True)
    a = parser.parse_args()
    print(json.dumps(score(a.secondary_sha256, a.primary_sha256), indent=2))
