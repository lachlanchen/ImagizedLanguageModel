from itertools import product

from scripts.audit_tla_phrase_coverage import exact_words, graph_counts


def test_bypass_and_union_match_exhaustive_paths():
    # 256 small graphs include inaccessible prefixes, dead suffixes, overlapping
    # spans, learned deletions, and an emitted empty-word-slot ID (zero).
    choices = [
        (0, 1, ()),
        (0, 2, (2,)),
        (0, 3, (2, 1)),
        (1, 2, (0,)),
        (1, 3, (1,)),
        (1, 4, (2,)),
        (2, 3, (2,)),
        (3, 4, (1,)),
    ]
    for bits in product((0, 1), repeat=len(choices)):
        edges = [[] for _ in range(4)]
        for bit, (start, end, ids) in zip(bits, choices):
            if bit:
                edges[start].append(dict(start=start, end=end, target_ids=ids))

        def walks(i):
            if i == 4:
                yield 0, ()
                return
            for n, seq in walks(i + 1):
                yield 1 + n, seq
            for edge in edges[i]:
                for n, seq in walks(edge["end"]):
                    yield n, edge["target_ids"] + seq

        paths = list(walks(0))
        complete = {seq for c, seq in paths if c == 0}
        expected_union = {w for seq in complete for w in seq}
        cost, words, _ = graph_counts(edges)
        assert cost == min(c for c, _ in paths)
        assert words == expected_union
        for goal in ((), (2,), (2, 1), (0, 1), (1, 2)):
            assert exact_words(edges, goal) == (goal in complete)
