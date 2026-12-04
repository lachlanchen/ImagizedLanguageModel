"""Independent replay of the registered same-base pair selection and assignment ledger."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data
from scripts.verify_definition_count_pairs import LOSS, LOSS_PIN, NATIVE_PIN, tile_words

ROOT = data.NATIVE.with_name("definition_count_same_base")
OUT = data.NATIVE.with_name("definition_count_loss_recount") / "same_base.json"
PROTOCOL = old.ROOT / "references/definition_count_same_base_protocol.md"
PROTOCOL_SHA = "8f2017f15083c6f8224babe721ea45af8ec4fa92c894d2c2bf27c392453f991d"
INTACT = ("ordered", "bag", "plain")
SWAPS = ("swap_head", "swap_affix")
ARMS = (*INTACT, *SWAPS, "overlap")
CHOICES = ("correct", "tie", "wrong")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def select_sources(split):
    source = list(data.sources(split))
    families = defaultdict(list)
    by_id = {r["id"]: r for r in source}
    for ordinal, row in enumerate(source):
        families[row["group"]].append((ordinal, row))
    selected = {}
    for group, items in families.items():
        options = []
        for (i, a), (j, b) in combinations(items, 2):
            if (a["base"], a["base_gloss"]) != (b["base"], b["base_gloss"]):
                continue
            if a["head"] == b["head"] or a["affix"] == b["affix"]:
                continue
            ids = tuple(sorted((a["id"], b["id"])))
            rank = old.digest(encode(["definition-count-base-v1", split, *ids]))
            options.append((rank, ids, min(i, j)))
        if options:
            rank, ids, ordinal = min(options)
            selected[group] = dict(
                ids=ids, rank=rank, ordinal=ordinal, candidates=len(options)
            )
    return by_id, dict(
        sorted(selected.items(), key=lambda kv: (kv[1]["ordinal"], kv[1]["ids"]))
    )


def open_selection(split, selected):
    refs = {r["id"]: r["definitions"] for r in data.references(split, NATIVE_PIN)}
    flags = {}
    for group, item in selected.items():
        a, b = (refs[sid] for sid in item["ids"])
        flags[group] = (a[0] in b, b[0] in a)
    return refs, flags


def enrollment(split):
    by_id, selected = select_sources(split)
    fingerprint = old.digest(
        encode([(g, it["ids"], it["rank"]) for g, it in selected.items()])
    )
    # No answer or primary loss is used to select a family or its representative pair.
    refs, flags = open_selection(split, selected)
    summary = dict(
        sources=len(by_id),
        source_eligible_families=len(selected),
        qualifying_source_pairs=sum(it["candidates"] for it in selected.values()),
        selected_sha256=fingerprint,
        ambiguous=sum(any(v) for v in flags.values()),
        first_in_partners_alternatives=sum(v[0] for v in flags.values()),
        second_in_partners_alternatives=sum(v[1] for v in flags.values()),
        retained=sum(not any(v) for v in flags.values()),
    )
    return by_id, selected, refs, flags, summary


def decide(value, tolerance):
    if abs(value) <= tolerance:
        return "tie"
    return "correct" if value > 0 else "wrong"


def arm_choice(record, value, tolerance):
    drift = abs(record["margin"] - float(value))
    old.check(drift < 1e-10, "Stored assignment margin differs")
    choice = decide(value, tolerance)
    old.check(choice == record["choice"], "Stored assignment decision differs")
    return choice, drift


def verify_split(split, ledger, primary):
    by_id, selected, refs, flags, qual = enrollment(split)
    ordinals = {sid: i for i, sid in enumerate(by_id)}
    outcomes = []
    max_drift = {m: 0.0 for m in ARMS}
    diag_drift = {m: 0.0 for m in INTACT}
    source_checks = target_checks = synthetic_checks = diagonal_checks = 0
    for group, item in selected.items():
        r = next(ledger)
        ids = item["ids"]
        old.check(
            r["split"] == split
            and r["group"] == group
            and r["ids"] == list(ids)
            and r["rank"] == item["rank"]
            and r["eligible_source_pairs"] == item["candidates"]
            and r["source_order"] == sorted(ordinals[x] for x in ids),
            "Mismatch in pair selection or order",
        )
        pair = [by_id[x] for x in ids]
        first = [refs[x][0] for x in ids]
        old.check(
            first == r["first_senses"]
            and (not any(flags[group])) == r["available"]
            and [p["head"] for p in pair] == r["heads"]
            and [p["affix"] for p in pair] == r["affixes"]
            and pair[0]["base"] == r["base"] == pair[1]["base"],
            "Mismatched pair or sense eligibility",
        )
        source_words = []
        answers = []
        for i, p in enumerate(pair):
            base = primary[(split, ids[i])]
            source = ink.source(*(p[k] for k in ink.FIELDS))
            target = ink.answer(first[i])
            old.check(
                group == base["group"]
                and old.digest(source)
                == p["source"]
                == r["sources"][i]
                == base["source"],
                "Source PNG or family mismatch",
            )
            old.check(
                old.digest(target) == r["targets"][i] == base["senses"][0]["target"],
                "First-sense PNG mismatch",
            )
            source_checks += 1
            target_checks += 1
            source_words.append(
                set(word for line in tile_words(source) for word in line)
            )
            (words,) = tile_words(target)
            answers.append(words)
        if any(flags[group]):
            old.check(
                "arms" not in r and "synthetic_sources" not in r,
                "Ambiguous pair received a decision",
            )
            continue
        arms = r["arms"]
        old.check(
            set(arms) == set(ARMS) and set(r["synthetic_sources"]) == set(SWAPS),
            "Wrong retained arms",
        )
        synthetic = {}
        for field in ("head", "affix"):
            key = "swap_" + field
            synthetic[key] = [
                old.digest(
                    ink.source(
                        **{f: pair[1 - i if f == field else i][f] for f in ink.FIELDS}
                    )
                )
                for i in (0, 1)
            ]
            old.check(
                synthetic[key] == r["synthetic_sources"][key], "Wrong exchanged image"
            )
            synthetic_checks += 2
        old.check(
            synthetic["swap_head"] == synthetic["swap_affix"][::-1]
            and arms["swap_head"]["matrix"] == arms["swap_affix"]["matrix"][::-1],
            "Row-reversed interventions disagree",
        )
        hits = [
            [sum(w in vocab for w in answer) for answer in answers]
            for vocab in source_words
        ]
        denom = [len(a) for a in answers]
        old.check(all(denom), "Blank target")
        frac = [[Fraction(h, denom[j]) for j, h in enumerate(line)] for line in hits]
        old.check(
            arms["overlap"]["matrix"] == [[float(q) for q in line] for line in frac],
            "Overlap matrix disagrees with the native word strips",
        )
        choices = {}
        for mode in ARMS:
            a = arms[mode]
            m = a["matrix"]
            old.check(
                len(m) == 2
                and all(
                    len(line) == 2 and all(math.isfinite(x) for x in line) for line in m
                ),
                "Invalid 2-by-2 matrix",
            )
            if mode == "overlap":
                # Exact cross-products. Every occurrence of a repeated target word counts.
                value = Fraction(
                    (hits[0][0] - hits[1][0]) * denom[1]
                    + (hits[1][1] - hits[0][1]) * denom[0],
                    denom[0] * denom[1],
                )
                tol = 0
            else:
                old.check(
                    all(x > 0 for line in m for x in line), "Nonpositive frozen cost"
                )
                value = math.fsum([m[0][1], m[1][0], -m[0][0], -m[1][1]])
                tol = 1e-9
            choices[mode], diff = arm_choice(a, value, tol)
            max_drift[mode] = max(max_drift[mode], diff)
            if mode in INTACT:
                for i, sid in enumerate(ids):
                    prior = primary[(split, sid)]["senses"][0]["bits"][mode]
                    error = abs(m[i][i] - prior)
                    old.check(error <= 1e-10, "Independent intact diagonal mismatch")
                    diag_drift[mode] = max(diag_drift[mode], error)
                    diagonal_checks += 1
        outcomes.append((group, choices))

    def tally(cases):
        result = {}
        for m in ARMS:
            freq = Counter(c[m] for _, c in cases)
            changes = Counter(c["ordered"] + "_to_" + c[m] for _, c in cases)
            result[m] = dict(
                counts={k: freq[k] for k in CHOICES}, transitions=dict(changes)
            )
        return result

    tied = [pair for pair in outcomes if pair[1]["overlap"] == "tie"]
    stats = dict(
        source_pairs=qual["qualifying_source_pairs"],
        families=qual["source_eligible_families"],
        ambiguous=qual["ambiguous"],
        retained=qual["retained"],
        all=tally(outcomes),
        overlap_tied=len(tied),
        tied=tally(tied),
        first_group={
            c: next((g for g, choices in outcomes if choices["ordered"] == c), None)
            for c in ("correct", "wrong")
        },
    )
    return dict(
        selection=qual,
        source_pngs_checked=source_checks,
        first_target_pngs_checked=target_checks,
        synthetic_pngs_checked=synthetic_checks,
        checked_diagonals=diagonal_checks,
        max_abs_diagonal_bits=diag_drift,
        max_abs_margin_difference=max_drift,
        synthetic_pairs_exact_row_reversals=len(outcomes),
        statistics=stats,
    )


def run(pin):
    old.check(old.sha(PROTOCOL) == PROTOCOL_SHA, "Wrong registered pair selection")
    seal = old.read(ROOT / "result.json", pin)
    expected = {
        PROTOCOL: PROTOCOL_SHA,
        data.RECEIPT: data.PREPARATION_SHA256,
        data.NATIVE / "freeze.json": NATIVE_PIN,
    }
    for path, h in expected.items():
        old.check(
            seal["bindings"].get(str(path.relative_to(old.ROOT))) == h,
            "Changed upstream seal",
        )
    for name, h in seal["bindings"].items():
        old.check(old.sha(old.ROOT / name) == h, "Unverified binding " + name)
    old.check(set(seal["files"]) == {"pairs.jsonl.gz"}, "Unexpected result files")
    loss = old.read(LOSS / "result.json", LOSS_PIN)
    old.check(
        loss["native_sha256"] == NATIVE_PIN
        and loss["fit_sha256"] == seal["bindings"][str(data.FIT.relative_to(old.ROOT))],
        "Different primary fitted model",
    )
    primary = {}
    for row in old.records(LOSS / "rows.jsonl.gz", loss["ledger_sha256"]):
        key = (row["split"], row["id"])
        old.check(key not in primary, "Duplicate primary row")
        primary[key] = row
    pairs = iter(old.records(ROOT / "pairs.jsonl.gz", seal["files"]["pairs.jsonl.gz"]))
    results = {}
    for split in data.SPLITS:
        v = verify_split(split, pairs, primary)
        old.check(
            v["statistics"] == seal["splits"][split],
            "Different summary, transition or first specimen",
        )
        results[split] = v
    old.check(next(pairs, None) is None, "Surplus published pairs")
    receipt = dict(
        result_sha256=pin,
        pairs_sha256=seal["files"]["pairs.jsonl.gz"],
        primary_loss_sha256=LOSS_PIN,
        primary_ledger_sha256=loss["ledger_sha256"],
        native_sha256=NATIVE_PIN,
        protocol_sha256=PROTOCOL_SHA,
        verification_code_sha256=old.sha(Path(__file__)),
        pixel_tokenizer_sha256=old.sha(
            old.ROOT / "scripts/verify_definition_count_pairs.py"
        ),
        splits=results,
        scope="One source-selected pair per internal old-FIT family; outcomes recalculated from sealed likelihood costs. Within each eligible pair, the two synthetic interventions reuse identical pages in reverse order.",
    )
    raw = (json.dumps(receipt, indent=2) + "\n").encode()
    if OUT.exists():
        old.check(OUT.read_bytes() == raw, "Independent receipt already differs")
    else:
        OUT.write_bytes(raw)
    print(old.digest(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result-sha", required=True)
    run(p.parse_args().result_sha)
