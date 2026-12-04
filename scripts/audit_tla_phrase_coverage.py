"""Post-freeze source gap and German word coverage recount for both native phrase graphs."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from ilm.tla_phrase_writer import PhraseWriter, file_sha
from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native

ROOT = data.ROOT
EVIDENCE = data.PUBLIC.parent
RELEASE = EVIDENCE / "tla_phrase_translation"
CAPACITY = EVIDENCE / "tla_phrase_held_capacity"
DEST = EVIDENCE / "tla_phrase_coverage"
TARGETS = ROOT / "artifacts/tla_phrase_capacity_inputs"
TARGET_SHA = "439ec24151b28b1411fd00358ffeae9e76bda64fb7f3ee1abe3543b7747f8f93"
CAP_SHA = "98b60277ba45e15fc21481e2060ebb1d20c8f6cc7b453669713c689af52ab46a"
PROTOCOL_SHA = "ecb13cc107880f735eabc292cd15bb5e7baf09101c3dc979b2d7b8846ad6462d"
MODES = ("context", "ink")


def demand(ok, message):
    if not ok:
        raise ValueError(message)


def graph_counts(edges):
    """Forward minimum pass cost, and union over precisely the edges on complete paths."""
    n = len(edges)
    cost = [0] + [n + 1] * n
    for i, layer in enumerate(edges):
        cost[i + 1] = min(cost[i + 1], cost[i] + 1)
        for e in layer:
            j = e["end"]
            demand(e["start"] == i < j <= n, "Invalid source interval")
            cost[j] = min(cost[j], cost[i])

    # Independent weighted interval packing from the right. The uncovered
    # positions complement the maximum nonoverlapping learned span lengths.
    best_covered = [0] * (n + 1)
    finish = [False] * n + [True]
    for i in reversed(range(n)):
        best_covered[i] = max(
            [best_covered[i + 1]]
            + [e["end"] - i + best_covered[e["end"]] for e in edges[i]]
        )
        finish[i] = any(finish[e["end"]] for e in edges[i])
    demand(cost[n] == n - best_covered[0], "Bypass cost disagreement")
    viable = [
        e
        for i, layer in enumerate(edges)
        if cost[i] == 0
        for e in layer
        if finish[e["end"]]
    ]
    union = {t for e in viable for t in e["target_ids"]}

    # Independent prefix-set recurrence. A disconnected suffix cannot move
    # a target word into the terminal set. Empty emissions still transfer reach.
    prefix = [None] * (n + 1)
    prefix[0] = set()
    for i, layer in enumerate(edges):
        if prefix[i] is None:
            continue
        for e in layer:
            j = e["end"]
            if prefix[j] is None:
                prefix[j] = set()
            prefix[j].update(prefix[i], e["target_ids"])
    demand(
        (cost[n] == 0) == finish[0] == (prefix[n] is not None),
        "Complete path disagreement",
    )
    demand((prefix[n] or set()) == union, "Viable target union disagreement")
    return cost[n], union, len(viable)


def exact_words(edges, target):
    """Match target slot IDs in order, including empty FIT word slots and null emissions."""
    reachable = [set() for _ in range(len(edges) + 1)]
    reachable[0].add(0)
    for i, options in enumerate(edges):
        for e in options:
            phrase = tuple(e["target_ids"])
            for pos in reachable[i]:
                if target[pos : pos + len(phrase)] == phrase:
                    reachable[e["end"]].add(pos + len(phrase))
    return len(target) in reachable[-1]


def pixels(archive, digest):
    png = archive.read(digest + ".png")
    demand(native.H(png) == digest, "Corrupt native PNG")
    return png


def assess(graph, archived, nearest, target_records, old, word_ids):
    edges = graph["edges"]
    cost, union, viable_edges = graph_counts(edges)
    complete = cost == 0
    demand(complete == graph["complete"], "Frozen model disagrees with graph")
    arm, output = archived
    demand(
        arm["status"] == ("phrase" if complete else "fallback_nearest"),
        "Route differs from original",
    )
    demand(arm["stop"] == "eos" and any(output), "Archived nonterminal or blank answer")
    if not complete:
        demand(
            arm["png"] == nearest["png"]
            and arm["trace"]["training_id"] == nearest["trace"]["training_id"],
            "Wrong intact-template fallback",
        )
    checks = []
    for (sha, words), capacity in zip(target_records, old, strict=True):
        ids = tuple(word_ids.get(w, -1) for w in words)
        missing_fit = sum(w == -1 for w in ids)
        missing_union = sum(w not in union for w in ids)
        phrase_exact = exact_words(edges, ids)
        observed = words == output
        nearest_exact = words == nearest["words"]
        route_exact = phrase_exact if complete else nearest_exact
        demand(capacity["target_png_sha256"] == sha, "Alternative order changed")
        prev = capacity["arm"]
        demand(
            prev["route"] == ("phrase" if complete else "nearest_fallback")
            and phrase_exact == bool(prev["phrases"]["matching_paths"])
            and prev["exact"] == route_exact
            and prev["beam_exact"] == observed,
            "Prior capacity or labels disagree",
        )
        demand(not observed or route_exact, "Emission exceeds capacity")
        demand(
            not phrase_exact or (complete and missing_union == 0),
            "Surface exceeds source-specific union",
        )
        checks.append(
            dict(
                target_png=sha,
                word_slots=len(ids),
                distinct_words=len(set(ids)),
                missing_fit_slots=missing_fit,
                missing_union_slots=missing_union if complete else None,
                fit_words=not missing_fit,
                union_words=complete and not missing_union,
                phrase_exact=phrase_exact,
                route_exact=route_exact,
                observed_exact=observed,
                nearest_exact=nearest_exact,
            )
        )
    return dict(
        source_words=len(edges),
        min_bypass=cost,
        complete=complete,
        no_edges=not any(edges),
        all_edges=sum(map(len, edges)),
        viable_edges=viable_edges,
        union_types=len(union),
        fallback_id=arm["trace"]["training_id"],
        output_png=arm["png"],
        alternatives=checks,
        **{
            name: any(r[name] for r in checks)
            for name in (
                "fit_words",
                "union_words",
                "phrase_exact",
                "route_exact",
                "observed_exact",
                "nearest_exact",
            )
        },
    )


def summarize(rows, mode):
    arms = [row[mode] for row in rows]
    counts = Counter()
    for a in arms:
        for key in (
            "complete",
            "no_edges",
            "fit_words",
            "union_words",
            "phrase_exact",
            "route_exact",
            "observed_exact",
            "nearest_exact",
        ):
            counts[key] += a[key]
        counts["complete_and_fit_words"] += a["complete"] and a["fit_words"]
        counts["fallback"] += not a["complete"]
        counts["fallback_exact"] += not a["complete"] and a["observed_exact"]
    hist = Counter(a["min_bypass"] for a in arms if not a["complete"])
    return dict(
        sources=len(rows),
        **counts,
        uncovered_min_bypass=dict(sorted(hist.items())),
        bypass_sum=sum(a["min_bypass"] for a in arms),
        positions=sum(a["source_words"] for a in arms),
    )


def run(output, projection):
    start = monotonic()
    demand(len(os.sched_getaffinity(0)) == 1, "Use one pinned CPU")
    demand(
        projection == TARGET_SHA and file_sha(TARGETS / "receipt.json") == projection,
        "Wrong reference seal",
    )
    receipt = json.loads((TARGETS / "receipt.json").read_bytes())
    demand(
        file_sha(ROOT / "references/tla_phrase_coverage_protocol.md") == PROTOCOL_SHA,
        "Protocol changed",
    )
    demand(file_sha(CAPACITY / "result.json") == CAP_SHA, "Capacity result changed")
    cap = json.loads((CAPACITY / "result.json").read_bytes())
    demand(
        file_sha(CAPACITY / "rows.jsonl.gz") == cap["rows_sha256"]
        and cap["target_projection"] == projection,
        "Unbound capacity rows",
    )
    for name, sha in receipt["files"].items():
        demand(file_sha(TARGETS / name) == sha, "Target bank changed")
    exact_path = EVIDENCE / "tla_phrase_assessment/exact.json"
    demand(file_sha(exact_path) == receipt["exact"], "Wrong raw exact scores")
    original_exact = json.loads(exact_path.read_bytes())
    data.authenticate(
        RELEASE / "freeze.json",
        receipt["native"],
        EVIDENCE / "tla_phrase_relay/freeze.json",
        receipt["relay"],
    )
    seal = json.loads((RELEASE / "freeze.json").read_bytes())
    for p, sha in seal["bindings"].items():
        demand(file_sha(ROOT / p) == sha, "Wrong frozen binding: " + p)
    writer = PhraseWriter.load(ROOT / "models/tla_phrase_writer")
    word_ids = {w: i for i, w in enumerate(writer.target_words)}
    from_fit = {
        w
        for surface in writer.nearest.train_outputs
        for w in writer.nearest.expand(surface)
    }
    demand(
        set(word_ids) == from_fit and len(word_ids) == len(writer.target_words),
        "FIT target word inventory differs",
    )
    prior_rows = list(native.records(CAPACITY / "rows.jsonl.gz"))
    rows = []
    with ZipFile(TARGETS / "targets.zip") as targets:
        for split, prefix in (("dev", ""), ("test", "test_")):
            cases = json.loads((RELEASE / (prefix + "emissions.json")).read_bytes())[
                "cases"
            ]
            prior = [r for r in prior_rows if r["split"] == split]
            with ZipFile(RELEASE / (prefix + "pixels.zip")) as bank:
                for case, older, source, gold in zip(
                    cases,
                    prior,
                    data.inputs(split),
                    native.records(TARGETS / (split + ".jsonl.gz")),
                    strict=True,
                ):
                    demand(
                        case["id"] == older["id"] == source.id == gold["id"],
                        "Source roster disagrees",
                    )
                    demand(
                        source.png == pixels(bank, case["source"])
                        and older["source"] == case["source"],
                        "Source pixels differ",
                    )
                    refs = []
                    for alt in gold["alternatives"]:
                        words = native.read(pixels(targets, alt["png"]))
                        demand(
                            words == native.words(alt["target"]) and any(words),
                            "Unverified target",
                        )
                        refs.append((alt["png"], words))
                    demand(refs, "No reference alternatives")
                    nearer = case["arms"]["nearest"]
                    nearest = dict(
                        nearer, words=native.read(pixels(bank, nearer["png"]))
                    )
                    row = dict(
                        split=split,
                        id=source.id,
                        component=source.component,
                        source=case["source"],
                    )
                    for mode in MODES:
                        arm = case["arms"][mode]
                        pred = native.read(pixels(bank, arm["png"]))
                        old = [
                            dict(target_png_sha256=r["target_png_sha256"], arm=r[mode])
                            for r in older["alternatives"]
                        ]
                        row[mode] = assess(
                            writer.lattice(source.png, mode),
                            (arm, pred),
                            nearest,
                            refs,
                            old,
                            word_ids,
                        )
                    rows.append(row)
    by_split = {}
    for split in ("dev", "test"):
        selected = [r for r in rows if r["split"] == split]
        by_split[split] = {mode: summarize(selected, mode) for mode in MODES}
        for mode in MODES:
            s = by_split[split][mode]
            demand(
                s["sources"] == seal["cases"][split]
                and s["observed_exact"]
                == original_exact["splits"][split]["arms"][mode]["exact"]
                and s["route_exact"]
                == cap["splits"][split]["all"][mode + "_reachable"],
                "Numerical recount failed",
            )
        by_split[split]["context_vs_ink_min_bypass"] = dict(
            Counter(
                "fewer"
                if r["context"]["min_bypass"] < r["ink"]["min_bypass"]
                else "more"
                if r["context"]["min_bypass"] > r["ink"]["min_bypass"]
                else "same"
                for r in selected
            )
        )
    ledger = gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)
    result = dict(
        protocol_sha256=PROTOCOL_SHA,
        source_sha256=file_sha(Path(__file__)),
        target_projection=projection,
        capacity_result=CAP_SHA,
        capacity_rows=cap["rows_sha256"],
        native=receipt["native"],
        relay=receipt["relay"],
        exact=receipt["exact"],
        rows_sha256=native.H(ledger),
        split=by_split,
        fit_word_types=len(word_ids),
        affinity=sorted(os.sched_getaffinity(0)),
        elapsed_seconds=monotonic() - start,
    )
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "coverage"
        stage.mkdir()
        (stage / "rows.jsonl.gz").write_bytes(ledger)
        (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(output)
    print(json.dumps(by_split), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection-sha256", required=True)
    p.add_argument("--output", type=Path, default=DEST)
    a = p.parse_args()
    run(a.output, a.projection_sha256)
