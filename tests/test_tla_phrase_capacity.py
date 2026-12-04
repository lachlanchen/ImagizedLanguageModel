"""Compare the prefix certificate with fully materialized tiny languages."""

from collections import Counter
from itertools import chain
from random import Random
from types import SimpleNamespace
import math

from ilm.visual_lm.phrase_lattice import admits
from ilm.visual_lm.tla_analogical_writer import flatten
from scripts.audit_tla_phrase_capacity import (
    certificates,
    common_coverings,
    phrase_paths,
)
from ilm.tla_phrase_writer import BOS, EOS, LanguageCounts, PhraseWriter, optical
from test_tla_phrase_writer import fixture


# Slot 0 is a genuine empty German slot. An edge with *no* slot IDs deletes.
SLOTS = ((), ("a",), ("a", "b"), ("b",))


def expand(ids):
    return tuple(SLOTS[i] for i in ids)


def graph(rows):
    return [
        [dict(start=i, end=end, target_ids=part) for end, part in options]
        for i, options in enumerate(rows)
    ]


def enumerate_covers(edges, i, prefix=()):
    if i == len(edges):
        yield prefix
    else:
        for e in edges[i]:
            yield from enumerate_covers(edges, e["end"], prefix + (e,))


def check(edges, targets):
    paths = list(enumerate_covers(edges, 0))
    streams = [
        tuple(chain.from_iterable(expand(e["target_ids"]) for e in path))
        for path in paths
    ]
    lattice = {"edges": edges, "complete": bool(paths)}
    old_graph = [
        [(e["end"], expand(e["target_ids"]), 0) for e in layer] for layer in edges
    ]
    for words in targets:
        target = flatten(words)
        result = phrase_paths(lattice, expand, words)
        expected = Counter()
        prefixes = []
        for path, stream in zip(paths, streams, strict=True):
            cells = flatten(stream)
            if cells == target:
                emitting = sum(bool(e["target_ids"]) for e in path)
                expected[min(2, len(path)), min(2, emitting)] += 1
            prefixes.append(
                next(
                    (
                        i
                        for i, pair in enumerate(zip(cells, target))
                        if pair[0] != pair[1]
                    ),
                    min(len(cells), len(target)),
                )
            )
        observed = {
            (g["steps_capped_at_two"], g["emitting_steps_capped_at_two"]): g["paths"]
            for g in result["groups"]
        }
        assert observed == dict(expected)
        assert result["complete_paths"] == len(paths)
        assert result["matching_paths"] == sum(expected.values())
        longest = max(prefixes, default=None)
        assert result["longest_prefix_cells"] == longest
        # Both no slots and one empty slot render the same 1x32 white sentinel.
        valid_words = ((), ((),)) if not target else (words,)
        assert any(admits(old_graph, w) for w in valid_words) == bool(expected)
        if not paths:
            assert result["failure"] == {"kind": "no_complete_output"}
        elif not expected:
            assert result["failure"] == {
                "kind": "cell" if longest < len(target) else "stop",
                "cell_offset": longest,
            }
        else:
            assert result["failure"] is None
            for g in result["groups"]:
                assert tuple(g["witness"]) in paths


def test_alternative_covers_nulls_and_dead_end_prefix():
    # The unfinishable branch emits "ab", longer than any viable first word.
    edges = graph(
        [
            [(1, (2,)), (2, ()), (2, (1,)), (3, (1,))],
            [],
            [(3, ()), (3, (1,)), (3, (0, 3))],
        ]
    )
    check(edges, [(), expand([1]), expand([1, 1]), expand([2]), expand([1, 0, 3])])
    assert phrase_paths({"edges": edges, "complete": True}, expand, expand([2]))[
        "failure"
    ] == {"kind": "cell", "cell_offset": 1}


def test_exact_prefix_but_no_stop_inside_word():
    check(graph([[(1, (2,))]]), [(), expand([1]), expand([2]), expand([3])])
    check(graph([[]]), [(), expand([3])])


def test_same_target_via_disjoint_legal_segmentations():
    left = {"edges": graph([[(2, (1, 3))], []]), "complete": True}
    right = {"edges": graph([[(1, (1,))], [(2, (3,))]]), "complete": True}
    words = expand([1, 3])
    assert phrase_paths(left, expand, words)["matching_paths"] == 1
    assert phrase_paths(right, expand, words)["matching_paths"] == 1
    assert common_coverings(left, right, expand, words)["matching_paths"] == 0


def test_writer_fixture_cross_spelling_native_copy_fallback_and_sentinel():
    writer, rows, palette, keys = fixture()
    image = optical().render
    source = image(((keys[2],), (keys[6],)), palette)
    target = image(rows[2].target, palette)
    report = certificates(writer, source, target)
    assert report["target_verbatim_fit"] and not report["target_equals_nearest"]
    assert [
        g["steps_capped_at_two"] for g in report["context"]["phrases"]["groups"]
    ] == [1, 2]
    assert [g["steps_capped_at_two"] for g in report["ink"]["phrases"]["groups"]] == [2]
    assert report["common_phrases"]["matching_paths"] == 1
    for mode in ("context", "ink"):
        for group in report[mode]["phrases"]["groups"]:
            replay = []
            for edge in group["witness"]:
                w = edge["witness"]
                a, b = w["target"]
                replay.extend(rows[int(w["id"])].target[a:b])
            assert image(tuple(replay), palette) == target
    unknown = image(((keys[-1],),), palette)
    fallback = certificates(writer, unknown, writer.predict(unknown, "nearest")["png"])
    assert fallback["ink"]["exact"] and fallback["ink"]["route"] == "nearest_fallback"
    white = image((), {})
    assert certificates(writer, white, white)["context"]["route"] == "empty_source"
    # Null is a real consuming edge even when it contributes zero pixels.
    writer.arms["ink"].edges[(0,)] = (1, [[[], 1, [0, 0, 1, 0, 0, "deletion"]]])
    null_source = image(((keys[0],),), palette)
    assert writer.predict(null_source, "ink")["status"] == "all_deleted"
    null = certificates(writer, null_source, white)["ink"]["phrases"]
    (group,) = null["groups"]
    assert null["matching_paths"] == 1 and group["emitting_steps_capped_at_two"] == 0


def test_width_32_discards_a_global_optimum_of_the_actual_motor():
    # Four favored choices after each of eight prefixes fill the beam.
    # A slightly worse fifth choice at the middle boundary can earn
    # a higher transition score after the next German word becomes visible.
    language = LanguageCounts(
        [[b, 17 if b < 12 else 16] for b in range(8, 16)] * 50, 18
    )
    ids = [range(8), range(8, 16), [16]]
    layers = graph([[(i + 1, (b,)) for b in words] for i, words in enumerate(ids)])
    for i, options in enumerate(layers):
        for e in options:
            count = 101 if i == 1 and e["target_ids"][0] < 12 else 100
            total = 804 if i == 1 else len(options) * 100
            e["logprob"] = math.log(count / total)
    lattice = {"edges": layers, "complete": True, "can_finish": [True] * 4}
    winner, beam_score, _ = PhraseWriter.best(
        SimpleNamespace(language=language), lattice
    )
    scores = []
    for path in enumerate_covers(layers, 0):
        score, last = 0.0, BOS
        sequence = []
        for e in path:
            (token,) = e["target_ids"]
            score += e["logprob"] - 0.65
            score += language.transition(last, token)
            last = token
            sequence.append(token)
        scores.append((score + language.transition(last, EOS), tuple(sequence)))
    best, target = min(scores, key=lambda entry: (-entry[0], entry[1]))

    def expand_ids(words):
        return tuple((word,) for word in words)

    assert target == (0, 12, 16) and winner == (0, 8, 16) and best > beam_score
    assert phrase_paths(lattice, expand_ids, expand_ids(target))["matching_paths"] == 1


def test_small_random_lattices_against_exhaustive_paths_and_existing_dp():
    rng = Random(20261204)
    for _ in range(96):
        n = rng.randint(1, 4)
        edges = graph(
            [
                [
                    (end, tuple(rng.randrange(4) for _ in range(rng.randrange(3))))
                    for end in range(i + 1, min(n, i + 3) + 1)
                    for _ in range(rng.randrange(3))
                ]
                for i in range(n)
            ]
        )
        outputs = {
            tuple(chain.from_iterable(expand(e["target_ids"]) for e in path))
            for path in enumerate_covers(edges, 0)
        }
        probes = [expand(rng.choices(range(4), k=rng.randrange(6))) for _ in range(8)]
        check(edges, [*outputs, *probes])
