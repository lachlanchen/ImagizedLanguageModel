#!/usr/bin/env python3
"""What a source-only selector between two frozen writers can gain, and what can show it.

Reads only frozen evidence of the opening-choice comparison:

* ``references/evidence/opening_choice/emissions.json`` (256 released pages, the two
  writers' outputs and their exact agreement with the reference),
* ``review_A.json`` and ``review_B.json`` (two masked reviews of the 32 assessed pages),
* ``references/evidence/opening_choice_routing/predictions.jsonl.gz`` (the source-only
  decisions of the registered routing rule on 1,024 training-only pages; no reference
  of those pages is read here).

It counts the cells of ``IlmTheory.Selector`` (who is faithful, who matches the
reference, whether the outputs differ), the terms of ``gain_sub_reference``, what the
frozen rule does on the assessed pages, and what the registered criterion can still
return given how often the frozen rule switches. Nothing is fitted.

    python3 scripts/selector_between_two_writers.py
"""
import gzip
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHOICE = ROOT / "references/evidence/opening_choice"
ROUTING = ROOT / "references/evidence/opening_choice_routing"
OUT = ROOT / "references/evidence/selector_gain/result.json"
THRESHOLD = 0.15


def tail(n, k, p=0.5):
    """P(X >= k) for X binomial(n, p)."""
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def sign_two_sided(gain, loss):
    n = gain + loss
    return 1.0 if n == 0 else min(1.0, 2 * tail(n, max(gain, loss)))


def sign_one_sided(gain, loss):
    return tail(gain + loss, gain)


def clopper_pearson(k, n, level=0.95):
    """Two-sided exact interval for a binomial share."""
    a = (1 - level) / 2

    def solve(f, target):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - tail(n, k, p), 1 - a)
    high = 1.0 if k == n else solve(lambda p: 1 - tail(n, k + 1, p), a)
    return [low, high]


def frozen_score(choice, boundary, choice_groups, boundary_groups):
    """The registered heuristic, from its two decisions."""
    if choice_groups < 2:
        return 0.0
    if boundary_groups < 2:
        return 1.0
    mass = choice["cut_mass"] * choice["resume_mass"] * choice["opening_mass"]
    return mass / (1 + math.log2(1 + boundary["support"]))


def auc(positive, negative):
    """Share of (positive, negative) pairs ordered correctly, ties at one half."""
    if not positive or not negative:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in positive for q in negative)
    return wins / (len(positive) * len(negative))


def pages_needed(rescue, harm, power=0.8, level=0.05, limit=6000):
    """Least number of calibration pages at which the one-sided exact sign test, among
    switched pages where exactly one writer is faithful, shows a gain with the stated
    power; `rescue` and `harm` are probabilities per page."""
    if rescue <= harm:
        return None
    both = rescue + harm
    rho = rescue / both
    reject = {}

    def rejects(m):
        if m not in reject:
            k = next((k for k in range(m + 1) if tail(m, k) <= level), None)
            reject[m] = 0.0 if k is None else tail(m, k, rho)
        return reject[m]
    n = 1
    while n <= limit:
        mean = n * both
        span = 8 * math.sqrt(mean) + 12
        lo, hi = max(0, int(mean - span)), min(n, int(mean + span))
        logp = [math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)
                + m * math.log(both) + (n - m) * math.log1p(-both) for m in range(lo, hi + 1)]
        got = sum(math.exp(lp) * rejects(m) for lp, m in zip(logp, range(lo, hi + 1)))
        if got >= power:
            return n
        n += 1 if n < 200 else 5
    return None


def main():
    emissions = json.loads((CHOICE / "emissions.json").read_text())
    reviews = [{r["id"]: r for r in json.loads((CHOICE / f"review_{x}.json").read_text())}
               for x in "AB"]

    def credited(answer):
        return all(r[answer]["grammar"] and r[answer]["meaning"] for r in reviews)

    assessed = [e for e in emissions
                if all(arm["id"] in reviews[0] for arm in e["arms"].values())]
    n = len(assessed)

    # ---- the assessed pages: faithfulness by review against agreement with the reference
    cells = Counter()
    rows = []
    for e in assessed:
        c, b = e["arms"]["choice"], e["arms"]["boundary"]
        row = dict(id=e["id"], a=credited(c["id"]), b=credited(b["id"]),
                   eC=bool(c["joint"]), eB=bool(b["joint"]), differ=c["image"] != b["image"],
                   two=c["groups"] >= 2,
                   score=frozen_score(c["decision"], b["decision"], c["groups"], b["groups"]))
        rows.append(row)
        cells[(row["a"], row["b"], row["eC"], row["eB"], row["differ"])] += 1
    alpha = sum(r["a"] and not r["b"] for r in rows)
    beta = sum(r["b"] and not r["a"] for r in rows)
    differ = [r for r in rows if r["differ"]]

    def terms(switch):
        """gain and the four masses of `gain_sub_reference`, in pages, for a switch rule."""
        on = [r for r in rows if switch(r)]
        g = sum(r["a"] - r["b"] for r in on)
        gref = sum(r["eC"] - r["eB"] for r in on)
        t = dict(switched=len(on), gain=g,
                 recovered=sum(r["a"] and not r["b"] for r in on),
                 harmed=sum(r["b"] and not r["a"] for r in on),
                 faithful_baseline_replaced=sum(r["b"] for r in on),
                 both_faithful=sum(r["a"] and r["b"] for r in on),
                 neither_faithful=sum(not r["a"] and not r["b"] for r in on),
                 reference_gain=gref,
                 alternative_faithful_without_matching=sum(r["a"] and not r["eC"] for r in on),
                 baseline_matching_without_faithful=sum(r["eB"] and not r["b"] for r in on),
                 baseline_faithful_without_matching=sum(r["b"] and not r["eB"] for r in on),
                 alternative_matching_without_faithful=sum(r["eC"] and not r["a"] for r in on),
                 interval_from_references_alone=[gref - sum(not r["eB"] for r in on),
                                                 gref + sum(not r["eC"] for r in on)])
        assert g == t["recovered"] - t["harmed"]
        assert g - gref == (t["alternative_faithful_without_matching"]
                            + t["baseline_matching_without_faithful"]
                            - t["baseline_faithful_without_matching"]
                            - t["alternative_matching_without_faithful"])
        return t

    panel = dict(
        pages=n,
        cells=[dict(alternative_faithful=k[0], baseline_faithful=k[1],
                    alternative_matches_reference=k[2], baseline_matches_reference=k[3],
                    outputs_differ=k[4], pages=v) for k, v in sorted(cells.items())],
        outputs_differ=len(differ),
        only_alternative_faithful=alpha, only_baseline_faithful=beta,
        ratio_a_selector_must_beat=str(Fraction(beta, alpha)),
        both_faithful_by_different_outputs=sum(r["a"] and r["b"] for r in differ),
        neither_faithful_outputs_differ=sum(not r["a"] and not r["b"] for r in differ),
        exclusive_successes_seen_by_reference=dict(
            alternative=sum(r["a"] and not r["b"] and r["eC"] and not r["eB"] for r in rows),
            baseline=sum(r["b"] and not r["a"] and r["eB"] and not r["eC"] for r in rows)),
        reference_matches_credited=dict(
            alternative=[sum(r["eC"] and r["a"] for r in rows), sum(r["eC"] for r in rows)],
            baseline=[sum(r["eB"] and r["b"] for r in rows), sum(r["eB"] for r in rows)]),
        faithful_without_matching=dict(
            alternative=[sum(r["a"] and not r["eC"] for r in rows), sum(not r["eC"] for r in rows)],
            baseline=[sum(r["b"] and not r["eB"] for r in rows), sum(not r["eB"] for r in rows)]),
        oracle=dict(**terms(lambda r: r["a"] and not r["b"]),
                    sign_one_sided=sign_one_sided(alpha, 0),
                    sign_two_sided=sign_two_sided(alpha, 0)),
        switch_on_every_difference=terms(lambda r: r["differ"]),
        switch_where_alternative_wrote_two_sentences=dict(
            **terms(lambda r: r["differ"] and r["two"]),
            sign_one_sided=sign_one_sided(sum(r["differ"] and r["two"] and r["a"] and not r["b"] for r in rows),
                                          sum(r["differ"] and r["two"] and r["b"] and not r["a"] for r in rows))),
        only_baseline_faithful_where_alternative_kept_one_sentence=sum(
            r["b"] and not r["a"] and not r["two"] for r in rows),
        frozen_rule=dict(threshold=THRESHOLD,
                         **terms(lambda r: r["differ"] and r["score"] >= THRESHOLD),
                         scores_only_alternative=sorted(r["score"] for r in rows if r["a"] and not r["b"]),
                         scores_only_baseline=sorted(r["score"] for r in rows if r["b"] and not r["a"]),
                         ordered_correctly=auc([r["score"] for r in rows if r["a"] and not r["b"]],
                                               [r["score"] for r in rows if r["b"] and not r["a"]])),
        exact_intervals=dict(
            only_alternative=clopper_pearson(alpha, n), only_baseline=clopper_pearson(beta, n),
            baseline_faithful_without_matching=clopper_pearson(
                sum(r["b"] and not r["eB"] for r in rows), sum(not r["eB"] for r in rows))))

    # ---- all released pages: what the reference can see
    ref = Counter()
    scored = []
    for e in emissions:
        c, b = e["arms"]["choice"], e["arms"]["boundary"]
        d = c["image"] != b["image"]
        ref[(bool(c["joint"]), bool(b["joint"]), d)] += 1
        scored.append(dict(eC=bool(c["joint"]), eB=bool(b["joint"]), differ=d,
                           score=frozen_score(c["decision"], b["decision"], c["groups"], b["groups"])))
    on = [r for r in scored if r["differ"] and r["score"] >= THRESHOLD]
    released = dict(
        pages=len(emissions),
        outputs_differ=sum(r["differ"] for r in scored),
        differ_and_neither_matches=ref[(False, False, True)],
        only_alternative_matches=ref[(True, False, True)],
        only_baseline_matches=ref[(False, True, True)],
        both_match_same_output=ref[(True, True, False)],
        same_output_no_match=ref[(False, False, False)],
        share_of_differences_the_reference_says_nothing_about=ref[(False, False, True)]
        / sum(r["differ"] for r in scored),
        frozen_rule=dict(switched=len(on),
                         reference_gain=sum(r["eC"] - r["eB"] for r in on),
                         only_alternative_matches=sum(r["eC"] and not r["eB"] for r in on),
                         only_baseline_matches=sum(r["eB"] and not r["eC"] for r in on),
                         ordered_correctly=auc([r["score"] for r in scored if r["eC"] and not r["eB"]],
                                               [r["score"] for r in scored if r["eB"] and not r["eC"]])))

    # ---- the registered routing diagnostic, from its source-only freeze
    with gzip.open(ROUTING / "predictions.jsonl.gz", "rt") as f:
        frozen = [json.loads(line) for line in f]
    block = 512
    switched = [i for i, r in enumerate(frozen) if r["pick"] == "choice"]
    recomputed = 0
    for r in frozen:
        c, b = r["choice_decision"], r["boundary_decision"]
        if c["action"] != "identity" and b.get("split"):
            recomputed += abs(frozen_score(c, b, 2, 2) - r["score"]) < 1e-9
    required = {}
    for loss in range(0, 6):
        required[loss] = next(g for g in range(loss + 1, 200) if sign_two_sided(g, loss) <= 0.05)
    best = sign_two_sided(len(switched), 0)
    routing = dict(
        pages=len(frozen),
        outputs_differ=sum(r["images"]["choice"] != r["images"]["boundary"] for r in frozen),
        alternative_keeps_one_sentence=sum(r["choice_decision"]["action"] == "identity" for r in frozen),
        score_recomputed_on=recomputed,
        scores_at_or_above_threshold=sum(r["score"] >= THRESHOLD for r in frozen),
        switched=len(switched),
        switched_by_block=[sum(i // block == k for i in switched) for k in range(len(frozen) // block)],
        largest_score=max(r["score"] for r in frozen),
        would_switch_at_lower_thresholds=dict(
            (str(t), sum(r["images"]["choice"] != r["images"]["boundary"] and r["score"] >= t
                         for r in frozen)) for t in (0.15, 0.1, 0.05, 0.02, 0.01)),
        both_split_and_differ=sum(r["images"]["choice"] != r["images"]["boundary"]
                                  and r["choice_decision"]["action"] != "identity"
                                  and bool(r["boundary_decision"].get("split")) for r in frozen),
        gains_required_two_sided_by_losses=required,
        smallest_two_sided_p_the_rule_can_reach=best,
        rule_can_meet_registered_criterion=bool(
            best <= 0.05 and all(sum(i // block == k for i in switched) > 0
                                 for k in range(len(frozen) // block))),
        expected_reference_exclusives_at_released_rates=dict(
            alternative=len(frozen) * released["only_alternative_matches"] / released["pages"],
            baseline=len(frozen) * released["only_baseline_matches"] / released["pages"]))

    # ---- how large an adjudicated calibration sample has to be
    a, b = alpha / n, beta / n
    sizes = []
    for caught, replaced in ((1.0, 0.0), (2 / 3, 0.0), (2 / 3, 0.25), (1 / 3, 0.0), (0.5, 0.25)):
        sizes.append(dict(share_of_alternative_exclusives_caught=caught,
                          share_of_baseline_exclusives_replaced=replaced,
                          gain_per_page=a * caught - b * replaced,
                          pages_for_power_0_8=pages_needed(a * caught, b * replaced)))
    calibration = dict(
        rates_from_assessed_pages=dict(only_alternative=a, only_baseline=b),
        least_recoveries_without_harm=dict(one_sided=next(m for m in range(1, 40) if 0.5 ** m <= 0.05),
                                           two_sided=next(m for m in range(1, 40) if 2 * 0.5 ** m <= 0.05)),
        hoeffding_half_width=dict((m, math.sqrt(2 * math.log(1 / 0.05) / m)) for m in (32, 256, 1024, 4096)),
        sizes=sizes)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        inputs=dict(emissions="references/evidence/opening_choice/emissions.json",
                    reviews=["references/evidence/opening_choice/review_A.json",
                             "references/evidence/opening_choice/review_B.json"],
                    routing_freeze="references/evidence/opening_choice_routing/predictions.jsonl.gz"),
        note="faithful = both masked reviewers credit grammar and meaning; counts are pages",
        assessed=panel, released=released, routing_freeze=routing, calibration=calibration),
        indent=1) + "\n")
    print(json.dumps(dict(assessed={k: v for k, v in panel.items() if k != "cells"},
                          released=released, routing_freeze=routing, calibration=calibration), indent=1))


if __name__ == "__main__":
    main()
