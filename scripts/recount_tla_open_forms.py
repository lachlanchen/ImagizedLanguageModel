"""Recount published word-reader scores directly from release records and publisher rows."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json

import numpy as np

from scripts.etym import tla_open_form_data as data
from scripts.reserve_tla_open_forms import ARMS, OUT, SPLITS, check, fit, native


FIELDS = ("lemma_id", "transliteration", "upos", "grammatical_gloss")


def raw_targets(stream, meta):
    address = meta["publisher_address"]
    stream.seek(address["offset"])
    buf = stream.read(address["length"])
    check(native.H(buf) == address["record_sha256"], "Wrong publisher row")
    row = json.loads(buf)
    cols = [
        row[field].split() if isinstance(row.get(field), str) else []
        for field in ("lemmatization", "transliteration", "UPOS", "glossing")
    ]
    lemma = [v.split("|") for v in cols[0]]
    count = len(meta["words"])
    if (
        not count
        or any(len(c) != count for c in cols)
        or any(len(l) != 2 or not all(l) for l in lemma)
    ):
        return [(None, None, None, None, None)] * count
    return [
        (lemma[i][0], cols[1][i], cols[2][i], cols[3][i], lemma[i][1])
        for i in range(count)
    ]


def counts_from_sets(selected, marks):
    return {k: len(selected & ids) for k, ids in marks.items()}


def paired(targets, hits, components, split):
    clusters = [
        sorted(v & targets) for _, v in sorted(components.items()) if v & targets
    ]
    # Drawing cluster names in repeated bootstrap trials is independent of
    # the primary scorer's per-word list and vectorized grouping implementation.
    rng = np.random.Generator(np.random.PCG64(74031 if split == "dev" else 74032))
    draws = rng.choice(len(clusters), (10000, len(clusters))) if clusters else None
    out = {}
    for arm in ARMS[1:]:
        learned, control = (
            hits["backoff"]["lemma_id"] & targets,
            hits[arm]["lemma_id"] & targets,
        )
        gains, losses = learned - control, control - learned
        delta = np.array(
            [
                (len(gains.intersection(c)) - len(losses.intersection(c))) / len(c)
                for c in clusters
            ]
        )
        out[arm] = dict(
            both=len(learned & control),
            neither=len(targets - learned - control),
            gains=len(gains),
            losses=len(losses),
            components=len(clusters),
            words=len(targets),
            component_mean=float(np.mean(delta)) if clusters else None,
            interval95=(
                np.quantile(np.mean(delta[draws], axis=1), [0.025, 0.975]).tolist()
                if clusters
                else None
            ),
        )
    return out


def run(result_sha, native_sha, shortlist_sha):
    result_path = OUT / "result.json"
    check(native.file_hash(result_path) == result_sha, "Wrong parent assessment SHA")
    result = json.loads(result_path.read_bytes())
    check(
        native.file_hash(data.FREEZE) == result["freeze_sha256"] == native_sha,
        "Native seal",
    )
    shortlist = data.ROOT / "references/evidence/tla_open_form_qwen/freeze.json"
    check(
        native.file_hash(shortlist)
        == result["shortlist_freeze_sha256"]
        == shortlist_sha,
        "Shortlist seal",
    )
    for name, sha in result["files"].items():
        check(native.file_hash(OUT / name) == sha, "Changed assessment product")
    prep = json.loads(data.RECEIPT.read_bytes())
    scores = iter(native.records(OUT / "scores.jsonl.gz"))
    counts = Counter()
    for row in fit.records(fit.checked("fit.jsonl.gz")):
        counts.update(l["lemma_id"] for l in row["labels"])
    dictionary = fit.dictionary()
    totals, gates = {}, {}
    with ExitStack() as stack:
        streams = {}
        for c, sha in prep["publisher_sha256"].items():
            path = data.original("tla_" + c + ".jsonl")
            check(native.file_hash(path) == sha, "Publisher file changed")
            streams[c] = stack.enter_context(path.open("rb"))
        for split in SPLITS:
            denominator = defaultdict(set)
            lines, comps = defaultdict(set), defaultdict(set)
            hits = {arm: defaultdict(set) for arm in ARMS}
            release = native.records(
                data.FREEZE.parent / (split + ".emissions.jsonl.gz")
            )
            for meta, case in zip(data.roster(split), release, strict=True):
                check(case["id"] == meta["id"], "Edition address mismatch")
                golds = raw_targets(streams[meta["corpus"]], meta)
                for w, g in zip(case["words"], golds, strict=True):
                    s = next(scores)
                    wid = w["id"]
                    check(
                        s["id"] == wid
                        and s["component"] == case["component"]
                        and s["gold"]["lemma_form"] == g[4]
                        and tuple(s["gold"][f] for f in FIELDS) == g[:4],
                        "Raw gold mismatch",
                    )
                    lines[case["id"]].add(wid)
                    comps[case["component"]].add(wid)
                    groups = ["all"]
                    if w["oov"]:
                        groups.extend(
                            [
                                "unseen",
                                "has_unseen_sign"
                                if w["unseen_sign_cells"]
                                else "all_signs_in_fit",
                            ]
                        )
                        if g[0] is None:
                            groups.append("unavailable")
                        elif not counts[g[0]]:
                            groups.append("unseen_id")
                        else:
                            groups.extend(
                                [
                                    "seen_id",
                                    "rare_1_to_4"
                                    if counts[g[0]] <= 4
                                    else "frequent_5_plus",
                                ]
                            )
                    else:
                        groups.append("known")
                    for name in groups:
                        denominator[name].add(wid)
                    actual = dictionary.get(g[0], {})
                    for arm in ARMS:
                        rec = w["arms"][arm]
                        pred = rec["predicted"]
                        correct = tuple(
                            pred[k] == g[j] and g[j] is not None
                            for j, k in enumerate(FIELDS)
                        )
                        flags = dict(zip(FIELDS, correct))
                        returned = rec["dictionary"] or {}
                        has_wording = returned.get("status") == "german" and bool(
                            returned["wording"]
                        )
                        flags.update(
                            answered=pred["lemma_id"] is not None,
                            joint_map=(
                                g[0] is not None and rec["joint_map"] == list(g[:4])
                            ),
                            dictionary_returns=has_wording,
                            exact_stored_wording=has_wording
                            and actual.get("status") == "german"
                            and actual["wording"] == returned["wording"],
                            correct_id_with_wording=has_wording and correct[0],
                        )
                        check(
                            pred == s["arms"][arm]["predicted"]
                            and rec["joint_map"] == s["arms"][arm]["joint_map"]
                            and all(
                                v == s["arms"][arm]["hits"][f]
                                for f, v in flags.items()
                                if f in (*FIELDS, "joint_map")
                            ),
                            "Word score mismatch",
                        )
                        for name, value in flags.items():
                            bucket = hits[arm][name]
                            if value:
                                bucket.add(wid)
            expected = result["splits"][split]
            for stratum, by_arm in expected["counts"].items():
                selected = denominator[stratum]
                for arm in ARMS:
                    raw = counts_from_sets(selected, hits[arm])
                    check(
                        dict(words=len(selected), **raw) == by_arm[arm],
                        "Stratum disagreement",
                    )
            for arm in ARMS:
                for field in ("joint_map", "lemma_id"):
                    check(
                        sum(group <= hits[arm][field] for group in lines.values())
                        == expected["whole_lines"][arm][field],
                        "Whole-line disagreement",
                    )
            contrasts = paired(denominator["unseen"], hits, comps, split)
            check(
                contrasts == expected["comparisons"],
                "Paired outcomes or bootstrap discrepancy",
            )
            gates[split] = all(
                contrasts[c]["interval95"] and contrasts[c]["interval95"][0] > 0
                for c in ("nearest", "bag")
            )
            check(gates[split] == expected["passed"], "Split decision differs")
            totals[split] = dict(
                lines=len(lines),
                words=len(denominator["all"]),
                oov=len(denominator["unseen"]),
                component_comparisons=len(contrasts),
            )
        check(
            next(scores, None) is None and result["passed"] == all(gates.values()),
            "Incomplete recount",
        )
    receipt = dict(
        result_sha256=result_sha,
        freeze_sha256=native_sha,
        shortlist_sha256=shortlist_sha,
        script_sha256=native.file_hash(__file__),
        splits=totals,
        gates=gates,
        verified=[
            "raw publisher offsets and labels",
            "all six marginal winners and joint tuple hits",
            "all reported arm counts by stratum",
            "all whole-line counts",
            "all raw paired cells, component point estimates and bootstrap intervals",
        ],
    )
    path = OUT / "recount.json"
    buf = native.dump(receipt) + b"\n"
    if path.exists():
        check(path.read_bytes() == buf, "Existing recount differs")
    else:
        path.write_bytes(buf)
    print(native.file_hash(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment-sha256", required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--shortlist-freeze-sha256", required=True)
    args = parser.parse_args()
    run(args.assessment_sha256, args.freeze_sha256, args.shortlist_freeze_sha256)
