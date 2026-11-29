"""Every derived number quoted in references/ilm_theory.md.

Inputs are the held-book counts reported for the matched consecutive-versus-
endpoint fit (64 new books; the local results file was not in the checkout when
this was written) and the descriptor-collision measurement. Usage:
    python3 scripts/ilm_theory_numbers.py references/evidence/ilm_theory_numbers.json
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTED = {
    "next_word_passages": 9216,
    "absent_passages": 6723,
    "two_word_eligible": 5618,
    "three_word_eligible": 5162,
    "arms": {
        "consecutive": {"first": 1145, "absent": 210, "two": 85, "three": 8},
        "endpoint": {"first": 897, "absent": 132, "two": 52, "three": 5},
        "local_count": {"first": 1308, "absent": 668, "two": 194, "three": 25},
    },
    "copa_mirrored_pairs": 500,
    "copa_both_correct_consecutive": 41,
    "first_word_misses": 8071,
    "misses_reference_lower": 8070,
}


def bkl(a, b):
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def main(out):
    r = REPORTED
    n, na = r["next_word_passages"], r["absent_passages"]
    npres = n - na
    pi = npres / n
    arms = {}
    for k, v in r["arms"].items():
        present = v["first"] - v["absent"]
        c1 = v["first"] / n
        c2 = v["two"] / r["two_word_eligible"]
        c3 = v["three"] / r["three_word_eligible"]
        arms[k] = dict(
            first_rate=c1,
            present_correct=present,
            present_rate=present / npres,
            absent_rate=v["absent"] / na,
            two_rate=c2,
            three_rate=c3,
            # Under the feedback identity these approximate teacher-forced
            # conditional accuracies; eligibility sets differ, so approximate.
            second_given_first=c2 / c1,
            third_given_two=c3 / c2,
            chunk_coherence_2=(c2 / c1) / c1,
        )
    vis, cnt = r["arms"]["consecutive"], r["arms"]["local_count"]
    decomposition = dict(
        present_advantage_visual_minus_count=(vis["first"] - vis["absent"]) - (cnt["first"] - cnt["absent"]),
        absent_deficit_visual_minus_count=vis["absent"] - cnt["absent"],
        net=vis["first"] - cnt["first"],
        oracle_router_ceiling=(vis["first"] - vis["absent"]) + cnt["absent"],
        oracle_router_rate=((vis["first"] - vis["absent"]) + cnt["absent"]) / n,
    )
    presence = {f"m={m}": bkl(pi, m) for m in (0.02, 0.05, 0.1, 0.15, 0.2, 0.27, 0.35, 0.5)}
    coll = json.loads((ROOT / "references/evidence/ilm_theory_descriptor_collisions.json").read_text())
    frac = coll["lowercase"]["df_weighted_fraction"]
    # Crude upper bound on H(X | R) for a 96-run window if context never
    # resolved a collision: one bit per colliding run (all classes have size 2).
    window_bits_upper = 96 * frac * 1.0
    copa = dict(
        both_correct=r["copa_both_correct_consecutive"],
        rate=r["copa_both_correct_consecutive"] / r["copa_mirrored_pairs"],
        premise_blind_ceiling=0,
        independent_fair_coin_expectation=0.25 * r["copa_mirrored_pairs"],
        flips_lower_bound=r["copa_both_correct_consecutive"],
    )
    result = dict(
        reported_inputs=r,
        true_visible_rate_pi=pi,
        arms=arms,
        present_absent_decomposition=decomposition,
        presence_only_gain_ceiling_nats=presence,
        descriptor_collision_df_fraction=frac,
        descriptor_window_entropy_upper_bits=window_bits_upper,
        copa=copa,
        search_error_rate_upper=(r["first_word_misses"] - r["misses_reference_lower"]) / r["first_word_misses"],
        capacity=dict(
            parameters=759351,
            bits_per_parameter_assumed=2.0,
            parametric_capacity_megabits=759351 * 2.0 / 1e6,
            note="2 bits/parameter is an empirical estimate for transformers (Allen-Zhu & Li 2024); an assumption, not a measurement for this model",
        ),
    )
    Path(out).write_text(json.dumps(result, indent=1))
    print(json.dumps(dict(pi=pi, decomposition=decomposition, arms={k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in arms.items()}, presence={k: round(v, 4) for k, v in presence.items()}, window_bits=window_bits_upper, copa=copa), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
