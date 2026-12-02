"""Count different attested sentences attached to identical available training evidence."""

from collections import Counter, defaultdict
from scripts.prepare_pictured_origin_prose import OUT
from scripts.train_dictionary_parts import write_json
from scripts.train_pictured_origin_prose import records


def main():
    dest = OUT / "identical_evidence.json"
    if dest.exists():
        raise FileExistsError(dest)
    groups = defaultdict(Counter)
    for r in records("train"):
        groups[tuple(r["values"])][r["text"]] += 1
    # With canonical row order and the same question the new writer receives identical inputs
    # in each group. Keeping the most frequent exact sentence gives that group's upper bound.
    pairs = [c for c in groups.values() if len(c) > 1]
    scores = dict(
        training_entries=sum(sum(c.values()) for c in groups.values()),
        field_sets=len(groups),
        ambiguous_sets=len(pairs),
        entries_in_ambiguous_sets=sum(sum(c.values()) for c in pairs),
        unavoidable_exact_errors=sum(sum(c.values()) - max(c.values()) for c in pairs),
    )
    write_json(dest, scores)
    print(scores)


if __name__ == "__main__":
    main()
