"""Score the registered original-print spelling and morphological analyses by family."""

import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path

import numpy as np

from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_printed_head_assessment import (
    BOOKS,
    EVIDENCE,
    OUT,
    PROTOCOL_SHA,
    coverage,
)
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    compact,
    file_sha,
    read_rows,
    sha,
)
from scripts.score_derivative_heads import verified

NATIVE = EVIDENCE / "printed_head_reading"
CANONICAL = EVIDENCE / "derivative_head_assessment/rows.jsonl.gz"
CANONICAL_SHA = "6cab133addfc073306ebd530d9e4d809868085da0be280cf401ea88da1bcd605"
EMITTED = ("greedy", "beam", "pooled", "literal")
ARMS = EMITTED + ("canonical_joint", "canonical_literal")
PAIRS = (
    ("beam", "greedy"),
    ("pooled", "greedy"),
    ("greedy", "literal"),
    ("greedy", "canonical_joint"),
    ("beam", "canonical_joint"),
    ("pooled", "canonical_joint"),
    ("literal", "canonical_literal"),
)
FIELDS = ("head", "base", "affix")
ENDPOINTS = ("head_hit", "pair_hit", "all_hit")


def grade(predicted, gold):
    output = {k: predicted[k] for k in (*FIELDS, "status")}
    for k in ("rule", "reason", "witness"):
        if k in predicted:
            output[k] = predicted[k]
    for k in FIELDS:
        output[k + "_hit"] = output[k] == gold[k]
    output["pair_hit"] = output["base_hit"] and output["affix_hit"]
    output["all_hit"] = output["head_hit"] and output["pair_hit"]
    return output


def certify_outputs(predictions):
    """Check the returned decisions and residual upper bounds from frozen CTC masses."""
    from ilm.derivative_ink import answer

    flags = {}
    with np.load(NATIVE / "frame_weights.npz", allow_pickle=False) as frames:
        require(
            frames.files == [p["source"] for p in predictions], "Different frame order"
        )
        for p in predictions:
            source = p["source"]
            weights = frames[source]
            require(
                weights.dtype == np.dtype("<f8")
                and weights.shape == (48, 27)
                and sha(weights.tobytes()) == p["frame_weights_sha256"],
                "Wrong frame scores",
            )
            path = weights.argmax(axis=1).tolist()
            spelling = "".join(
                chr(96 + k)
                for i, k in enumerate(path)
                if k and (i == 0 or path[i - 1] != k)
            )
            arms = p["arms"]
            require(
                arms["greedy"]["head"] == spelling,
                "Greedy path does not collapse to the emitted spelling",
            )
            for arm in arms.values():
                require(
                    sha(answer(arm["head"])) == arm["canonical_head_png"],
                    "Canonical optical output changed",
                )
            cert = p["certificate"]
            weights_by_word = {
                w: int(v) for w, v in cert["spelling_numerators"].items()
            }
            gap = int(cert["denominator"]) - sum(weights_by_word.values())
            require(
                gap >= 0 and gap == int(cert["residual"]),
                "Spelling mass does not partition the model output",
            )
            words = sorted(weights_by_word, key=lambda w: (-weights_by_word[w], w))
            head = cert["head_choice"]
            rival = max([gap] + [weights_by_word[w] for w in words[1:]])
            require(
                words[0] == head["value"] == arms["beam"]["head"]
                and int(head["rival_upper"]) == rival
                and head["certified"] == (weights_by_word[words[0]] > rival),
                "Changed spelling winner or bound",
            )
            analysis = {
                w: (tuple(a) if a is not None else None)
                for w, a in cert["candidate_analyses"].items()
            }
            require(set(analysis) == set(words), "Missing candidate analyses")
            groups = Counter()
            for w, mass in weights_by_word.items():
                groups[analysis[w]] += mass
            ranked = sorted(groups, key=lambda a: (-groups[a], a is None, a or ()))
            label = ranked[0]
            base = cert["pair_choice"]
            winner = tuple(base["value"]) if base["value"] is not None else None
            rival = gap + max((groups[a] for a in ranked[1:]), default=0)
            representative = next(w for w in words if analysis[w] == label)
            pooled = arms["pooled"]
            actual = (
                (pooled["base"], pooled["affix"]) if pooled["status"] == "ok" else None
            )
            require(
                actual == winner == label
                and representative == pooled["head"]
                and int(base["rival_upper"]) == rival
                and base["certified"] == (groups[label] > rival),
                "Changed pooled decision, representative spelling or bound",
            )
            flags[source] = dict(head=head["certified"], pair=base["certified"])
    return flags


def enroll(reservation_sha, native_sha):
    receipt = OUT / "reservation.json"
    obs = OUT / "observations.jsonl.gz"
    require(file_sha(receipt) == reservation_sha, "Changed assessor enrollment")
    reservation = read(receipt)
    require(
        file_sha(obs) == reservation["rows_sha256"]
        and reservation["protocol_sha256"] == PROTOCOL_SHA,
        "Changed observation ledger",
    )
    manifest = verified(NATIVE / "freeze.json", native_sha)
    require(
        manifest["reservation_sha256"] == reservation_sha
        and manifest["preparation_sha256"] == reservation["preparation_sha256"]
        and {"emissions.jsonl.gz", "frame_weights.npz"} <= set(manifest["files"]),
        "Missing or changed sources or native files",
    )
    require(file_sha(CANONICAL) == CANONICAL_SHA, "Changed original canonical grades")
    sources = read_rows(obs)
    canonical = {r["id"]: r for r in read_rows(CANONICAL)}
    predictions = read_rows(NATIVE / "emissions.jsonl.gz")
    crops = {r["source"]: r for r in predictions}
    require(
        len(crops) == len(predictions) and set(crops) == {r["source"] for r in sources},
        "Duplicate, missing or extra optical input",
    )
    for digest, p in crops.items():
        require(
            p["id"] == digest and set(p["arms"]) == set(EMITTED),
            "Wrong optical release",
        )
        require(
            p["arms"]["literal"]["head"] == p["arms"]["greedy"]["head"],
            "Unmatched literal spelling",
        )
    certificates = certify_outputs(predictions)
    rows = []
    for s in sources:
        gold = canonical[s["id"]]
        require(
            all(gold[k] == s[k] for k in ("split", "ordinal", "group", "head"))
            and gold["clean"] == s["graph_clean"],
            "Canonical request or exposure mismatch",
        )
        p = crops[s["source"]]
        arms = {a: grade(v, gold) for a, v in p["arms"].items()}
        for rule in ("joint", "literal"):
            previous = dict(gold["arms"][rule], head=gold["head"])
            arms["canonical_" + rule] = grade(previous, gold)
            require(
                arms["canonical_" + rule]["pair_hit"] == previous["exact"],
                "Changed canonical grade",
            )
        for a in EMITTED:
            if arms[a]["head_hit"]:
                canonical_arm = arms[
                    "canonical_literal" if a == "literal" else "canonical_joint"
                ]
                require(
                    all(
                        arms[a][k] == canonical_arm[k]
                        for k in ("base", "affix", "status")
                    ),
                    "Equal spelling yielded different morphology",
                )
        rows.append(
            dict(
                s,
                base=gold["base"],
                affix=gold["affix"],
                arms=arms,
                certificate=certificates[s["source"]],
            )
        )
    return reservation, rows, predictions


def specimen(r):
    return {
        k: r[k]
        for k in (
            "id",
            "group",
            "split",
            "ordinal",
            "book",
            "source",
            "location",
            "head",
            "base",
            "affix",
        )
    }


def summarize(rows):
    counts = coverage(rows)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    arms = {}
    for a in ARMS:
        values = [r["arms"][a] for r in rows]
        arms[a] = dict(
            hits={
                e: sum(v[e] for v in values)
                for e in (*ENDPOINTS, "base_hit", "affix_hit")
            },
            spelling_and_pair={
                f"{h}_{p}": sum(
                    v["head_hit"] == h and v["pair_hit"] == p for v in values
                )
                for h in (True, False)
                for p in (True, False)
            },
            family_all_accuracy=(
                float(
                    np.mean(
                        [
                            np.mean([r["arms"][a]["all_hit"] for r in members])
                            for members in by_group.values()
                        ]
                    )
                )
                if by_group
                else None
            ),
            status=Counter(v["status"] for v in values),
        )
    certificates = {k: sum(r["certificate"][k] for r in rows) for k in ("head", "pair")}
    return dict(counts=counts, arms=arms, certified=certificates)


def compare(rows, split):
    groups = sorted({r["group"] for r in rows})
    group_idx = {k: i for i, k in enumerate(groups)}
    indexes = np.array([group_idx[r["group"]] for r in rows], dtype=int)
    if groups:
        rng = np.random.default_rng(20261208 if split == "dev" else 20261209)
        # One shared resample per split/stratum for every paired endpoint.
        draw = rng.integers(len(groups), size=(10000, len(groups)))
        sizes = np.bincount(indexes)
    comparisons = {}
    for a, b in PAIRS:
        pair = {}
        different_heads = [
            r for r in rows if r["arms"][a]["head"] != r["arms"][b]["head"]
        ]
        pair["head_changed"] = len(different_heads)

        def same_analysis(r):
            return all(r["arms"][a][k] == r["arms"][b][k] for k in ("base", "affix"))

        pair["pair_changed"] = sum(not same_analysis(r) for r in rows)
        pair["head_changed_pair_equal"] = sum(map(same_analysis, different_heads))
        for e in ENDPOINTS:
            x = np.array([r["arms"][a][e] for r in rows], dtype=bool)
            y = np.array([r["arms"][b][e] for r in rows], dtype=bool)
            delta = x.astype(int) - y.astype(int)
            gains, losses = np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)
            arm_delta = np.bincount(indexes, weights=delta) / sizes if groups else None
            pair[e] = dict(
                both=int(np.sum(x & y)),
                gain=len(gains),
                loss=len(losses),
                neither=int(np.sum(~x & ~y)),
                row_delta=float(delta.mean()) if groups else None,
                component_delta=float(arm_delta.mean()) if groups else None,
                interval=np.percentile(
                    arm_delta[draw].mean(axis=1), [2.5, 97.5]
                ).tolist()
                if groups
                else None,
                first_gain=(rows[gains[0]]["id"] if len(gains) else None),
                first_loss=(rows[losses[0]]["id"] if len(losses) else None),
            )
        comparisons[a + "_minus_" + b] = pair
    return comparisons


def strata(rows):
    yield "all", rows
    for seen in (False, True):
        name = "optical_seen" if seen else "optical_unseen"
        subset = [r for r in rows if r["seen"] == seen]
        yield name, subset
        for clean in (True, False):
            yield (
                name + ("_clean" if clean else "_overlap"),
                [r for r in subset if r["graph_clean"] == clean],
            )
    for clean in (True, False):
        yield (
            "graph_clean" if clean else "graph_overlap",
            [r for r in rows if r["graph_clean"] == clean],
        )


def repeated_sources(rows):
    heads = defaultdict(dict)
    for r in rows:
        heads[r["head"]][r["book"]] = r
    repeated = [v for v in heads.values() if len(v) > 1]
    return dict(
        heads=len(repeated),
        different_by_arm={
            a: sum(
                len({r["arms"][a]["head"] for r in v.values()}) > 1 for v in repeated
            )
            for a in EMITTED
        },
    )


def score(reservation_sha, native_sha):
    reservation, rows, predictions = enroll(reservation_sha, native_sha)
    outcomes, examples = {}, {}
    for split in SPLITS:
        selected = [r for r in rows if r["split"] == split]
        main = [r for r in selected if r["priority"]]
        subsets = dict(priority=main, all_books=selected)
        subsets.update({b: [r for r in selected if r["book"] == b] for b in BOOKS})
        scope = {}
        first = {}
        for label, members in subsets.items():
            tables = {}
            for cohort, sub in strata(members):
                table = summarize(sub)
                if label != "all_books":
                    table["paired"] = compare(sub, split)
                tables[cohort] = table
            scope[label] = tables
            if label in BOOKS:
                first[label] = {
                    a: next(
                        (specimen(r) for r in members if not r["arms"][a]["all_hit"]),
                        None,
                    )
                    for a in EMITTED
                }
        for cohort, sub in (
            ("priority", main),
            ("priority_optical_unseen", [r for r in main if not r["seen"]]),
        ):
            first[cohort] = {}
            for a, b in PAIRS:
                first[cohort][a + "_minus_" + b] = {}
                for e in ENDPOINTS:
                    cases = {}
                    for name, x, y in (("gain", True, False), ("loss", False, True)):
                        r = next(
                            (
                                r
                                for r in sub
                                if r["arms"][a][e] == x and r["arms"][b][e] == y
                            ),
                            None,
                        )
                        cases[name] = (
                            None
                            if r is None
                            else dict(
                                specimen(r),
                                candidate=r["arms"][a],
                                control=r["arms"][b],
                            )
                        )
                    first[cohort][a + "_minus_" + b][e] = cases
        distinct = {(r["book"], r["head"]): r for r in selected}.values()
        unique = {
            b: {
                a: sum(r["arms"][a]["head_hit"] for r in distinct if r["book"] == b)
                for a in EMITTED
            }
            for b in BOOKS
        }
        outcomes[split] = dict(
            tables=scope,
            repeated_book_heads=repeated_sources(selected),
            unique_book_head_spelling=unique,
        )
        examples[split] = first
    decision = {}
    for a in EMITTED:
        split_pass = {}
        for split in SPLITS:
            table = outcomes[split]["tables"]["priority"]["optical_unseen"]
            split_pass[split] = (
                table["arms"][a]["hits"]["all_hit"] * 2 > table["counts"]["requests"]
                if reservation["splits"][split]["feasible"]
                else None
            )
        decision[a] = dict(
            splits=split_pass,
            passed=all(split_pass.values()) if reservation["feasible"] else None,
        )
    intervals = {
        s: outcomes[s]["tables"]["priority"]["optical_unseen"]["paired"][
            "pooled_minus_greedy"
        ]["all_hit"]["interval"]
        for s in SPLITS
    }
    decision["pooling_gain"] = (
        all(bounds[0] > 0 for bounds in intervals.values())
        if reservation["feasible"]
        else None
    )
    files = {
        "rows.jsonl.gz": gzip.compress(
            b"".join(compact(r) + b"\n" for r in rows), mtime=0
        ),
        "specimens.json": encode(examples),
        "tables.json": encode(outcomes),
    }
    for name, raw in files.items():
        save(OUT / name, raw)
    result = dict(
        registration=PROTOCOL_SHA,
        native=native_sha,
        reservation=reservation_sha,
        canonical=CANONICAL_SHA,
        unique_crops=len(predictions),
        feasible=reservation["feasible"],
        decisions=decision,
        splits={s: outcomes[s]["tables"]["priority"]["optical_unseen"] for s in SPLITS},
        files={name: file_sha(OUT / name) for name in files},
        scorer=file_sha(Path(__file__)),
    )
    save(OUT / "result.json", encode(result))
    print(file_sha(OUT / "result.json"), decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reservation_sha256")
    parser.add_argument("native_sha256")
    args = parser.parse_args()
    score(args.reservation_sha256, args.native_sha256)
