"""Exact German surface capacity of the Egyptian writer's source-only lattice."""

from collections import defaultdict

from ilm.tla_phrase_writer import optical
from scripts.etym.tla_translation_data import read as read_words

flatten = optical().flatten
WHITE = optical().WHITE


def matching_cells(target, offset, segment):
    """Number of consecutive native cells shared from this boundary."""
    count = 0
    for actual in segment:
        if offset + count == len(target) or actual != target[offset + count]:
            break
        count += 1
    return count


def failure(target, longest, exact):
    if exact:
        return None
    if longest is None:
        return {"kind": "no_complete_output"}
    kind = "cell" if longest < len(target) else "stop"
    return {"kind": kind, "cell_offset": longest}


def phrase_paths(lattice, expand, target_words):
    """Count complete target-producing paths, grouped by steps and emitting steps.

    Counts concern distinct retained edges. Multiple FIT witnesses for one
    edge do not multiply the number of coverings. Each count has one witness.
    Both step counts are clipped at two in the *group key* only.
    """
    layers = lattice["edges"]
    n = len(layers)
    target = flatten(target_words)
    completions = [0] * n + [1]
    for i in reversed(range(n)):
        for edge in layers[i]:
            end = edge["end"]
            if edge["start"] != i or not i < end <= n:
                raise ValueError("Phrase edge violates monotone source coverage")
            completions[i] += completions[end]
    if n and "complete" in lattice and bool(completions[0]) != lattice["complete"]:
        raise ValueError("Lattice completeness disagrees with backward path count")
    if not n or not completions[0]:
        return {
            "complete_paths": 0,
            "matching_paths": 0,
            "groups": [],
            "longest_prefix_cells": None,
            "failure": failure(target, None, False),
        }

    # State = (target cell offset, capped number of edges, capped number
    # of non-null edges). The latter also remembers whether a word slot has
    # been appended, even when that slot was empty and painted zero cells.
    initial = (0, 0, 0)
    counts = [defaultdict(int) for _ in range(n + 1)]
    counts[0][initial] = 1
    parents = [{} for _ in range(n + 1)]
    longest = 0
    for i, options in enumerate(layers):
        if not counts[i]:
            continue
        for edge in options:
            end = edge["end"]
            if not completions[end]:
                continue
            words = expand(edge["target_ids"])
            segment = flatten(words)
            joined = (WHITE,) + segment if words else ()
            for state, paths in counts[i].items():
                j, steps, emitted = state
                piece = joined if emitted else segment
                shared = matching_cells(target, j, piece)
                longest = max(longest, j + shared)
                if shared != len(piece):
                    continue
                nxt = (j + shared, min(2, steps + 1), min(2, emitted + bool(words)))
                counts[end][nxt] += paths
                parents[end].setdefault(nxt, (state, edge))

    groups = []
    for state, paths in sorted(counts[n].items()):
        j, steps, emitted = state
        if j != len(target):
            continue
        witness = []
        cursor = n
        while cursor:
            state, edge = parents[cursor][state]
            witness.append(edge)
            cursor = edge["start"]
        witness.reverse()
        replay = tuple(word for e in witness for word in expand(e["target_ids"]))
        if flatten(replay) != target:
            raise AssertionError("Witness failed native-cell reconstruction")
        groups.append(
            {
                "steps_capped_at_two": steps,
                "emitting_steps_capped_at_two": emitted,
                "paths": paths,
                "witness": witness,
            }
        )
    exact = sum(g["paths"] for g in groups)
    return {
        "complete_paths": completions[0],
        "matching_paths": exact,
        "groups": groups,
        "longest_prefix_cells": longest,
        "failure": failure(target, longest, exact),
    }


def common_coverings(left, right, expand, target_words):
    """Use only spans with the same source offsets and native emission in both tables."""
    if len(left["edges"]) != len(right["edges"]):
        raise ValueError("Key modes have different source lengths")

    def identity(edge):
        return edge["start"], edge["end"], expand(edge["target_ids"])

    shared = []
    for layer, other in zip(left["edges"], right["edges"], strict=True):
        retained = {identity(e) for e in other}
        shared.append([e for e in layer if identity(e) in retained])
    return phrase_paths({"edges": shared}, expand, target_words)


def _route(lattice, expand, target_words, nearest):
    phrases = phrase_paths(lattice, expand, target_words)
    if phrases["complete_paths"]:
        return dict(
            route="phrase",
            exact=bool(phrases["matching_paths"]),
            longest_prefix_cells=phrases["longest_prefix_cells"],
            failure=phrases["failure"],
            phrases=phrases,
        )
    if lattice["words"]:
        route, output = "nearest_fallback", nearest
    else:
        route, output = "empty_source", ()
    target = flatten(target_words)
    longest = matching_cells(target, 0, output)
    return dict(
        route=route,
        exact=output == target,
        longest_prefix_cells=longest,
        failure=failure(target, longest, output == target),
        phrases=phrases,
    )


def certificates(writer, source_png, target_png):
    """Test both key modes and their common phrase actions on the same native target."""
    context = writer.lattice(source_png, mode="context")
    ink = writer.lattice(source_png, mode="ink")

    def offsets(lattice):
        return [(w["start"], w["end"], w["form_sha256"]) for w in lattice["words"]]

    if offsets(context) != offsets(ink):
        raise ValueError("Key modes disagree on the pictured source words")
    nearest = flatten(read_words(writer.predict(source_png, mode="nearest")["png"]))
    target_words = read_words(target_png)
    target = flatten(target_words)
    return {
        "source_words": len(context["words"]),
        "target_cells": len(target),
        "target_verbatim_fit": writer.verbatim_train(target_words),
        "target_equals_nearest": target == nearest,
        "context": _route(context, writer.expand, target_words, nearest),
        "ink": _route(ink, writer.expand, target_words, nearest),
        "common_phrases": common_coverings(context, ink, writer.expand, target_words),
    }
