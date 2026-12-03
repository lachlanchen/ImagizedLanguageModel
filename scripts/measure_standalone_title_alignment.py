"""Count exact whole-title paths in training annotations, independently of their factual quality."""

from collections import Counter
from time import monotonic
import json
import os
import resource

from scripts.etym import prepare_decontext
from scripts.train_standalone_sentence import ROOT, TrainingInk, file_hash
from ilm.visual_lm.standalone_sentence import difference


def title_starts(source, answer, title):
    """For a fixed inserted title, its two surrounding target spans determine the cut."""
    starts = []
    for left in range(len(answer) - len(title) + 1):
        if answer[left : left + len(title)] != title:
            continue
        after = answer[left + len(title) :]
        right = len(source) - len(after)
        if left <= right and source[:left] == answer[:left] and source[right:] == after:
            starts.append((left, right))
    return starts


def exhaustive_by_source(source, answer, title):
    # Independent length identity fixes the width of the removed source interval.
    removed = len(source) + len(title) - len(answer)
    return [
        (i, i + removed)
        for i in range(len(source) - removed + 1)
        if removed >= 0 and source[:i] + title + source[i + removed :] == answer
    ]


def measure():
    ink = TrainingInk()
    totals, items = Counter(), Counter()
    gained = []
    start = monotonic()
    for row in prepare_decontext.samples("train"):
        totals["source_items"] += 1
        totals["impossible_votes"] += sum(
            a["category"] == "IMPOSSIBLE" for a in row["annotations"]
        )
        flags = set()
        if not row["targets"]:
            totals["items_no_feasible_target"] += 1
            continue
        try:
            title = ink.words(row["title"])
            original = ink.words(row["sentence"])
        except ValueError:
            totals["unrenderable_sources"] += 1
            continue
        if not title or not original:
            totals["empty_title_or_source"] += 1
            continue
        seen = set()
        for target in row["targets"]:
            try:
                answer = ink.words(target)
            except ValueError:
                totals["unrenderable_targets"] += 1
                continue
            if not answer:
                totals["empty_targets"] += 1
                continue
            if answer in seen:
                totals["duplicate_visual_target"] += 1
                continue
            seen.add(answer)
            if answer == original:
                flags.add("identity")
                totals["identity"] += 1
                continue
            flags.add("changed")
            totals["changed"] += 1
            lo, hi, new = difference(original, answer)
            exact = title_starts(original, answer, title)
            if exact != exhaustive_by_source(original, answer, title):
                raise ValueError("Target-first and source-first edit sets differ")
            minimal = new == title
            if minimal and (lo, hi) not in exact:
                raise ValueError("Shortest title path disappeared")
            if exact:
                flags.add("whole_title")
                totals["whole_title"] += 1
            if minimal:
                flags.add("shortest_title")
                totals["shortest_title"] += 1
            if exact and not minimal:
                flags.add("hidden_title")
                totals["hidden_title"] += 1
                partial = bool(new) and any(
                    title[i : i + len(new)] == new for i in range(len(title))
                )
                if partial:
                    flags.add("hidden_with_partial_copy")
                    totals["hidden_with_partial_copy"] += 1
                gained.append(
                    dict(
                        id=row["id"],
                        removed=hi - lo,
                        minimal_added=len(new),
                        title_length=len(title),
                        full_title_gaps=exact,
                        shortest_gap=[lo, hi],
                        partial_title=partial,
                    )
                )
        items.update(flags)
    fraction = (
        totals["hidden_title"] / totals["whole_title"] if totals["whole_title"] else 0
    )
    result = dict(
        pair_counts=totals,
        item_counts=items,
        hidden_fraction=fraction,
        all_gains=gained,
        losses=0,
        qualifies_alignment_comparison=fraction >= 0.05
        and totals["hidden_title"] >= 20,
        seconds=monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        preparation_sha256=file_hash(prepare_decontext.PUBLIC / "preparation.json"),
    )
    if result["seconds"] >= 1200 or result["peak_rss_kib"] >= 4 * 1024**2:
        raise RuntimeError("Registered resource ceiling exceeded")
    return result


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1:
        raise SystemExit("Use one assigned CPU core")
    path = ROOT / "references/evidence/standalone_title_alignment/result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit("Terminal result already exists")
    result = measure()
    with path.open("x") as out:
        out.write(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "all_gains"})
