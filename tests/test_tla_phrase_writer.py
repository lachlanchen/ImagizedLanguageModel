from collections import defaultdict
from hashlib import sha256
import math
from types import SimpleNamespace

import numpy as np

from ilm.tla_phrase_writer import PhraseWriter, decode, form_key, optical
from scripts.train_tla_phrases import align, fit_arm, intervals, project


def tile(n):
    raw = bytes([n]) * 1024
    return sha256(raw).hexdigest(), raw


def fixture():
    """Three genuine-address-shaped toy rows and their native source images."""
    keys, blobs = zip(*(tile(n) for n in range(1, 10)))
    palette = dict(zip(keys, blobs))
    a, b, c, x, y, z, p, q, r = keys
    raw = [
        (((a,), (b,)), ((x,), (y,))),
        (((c,), (b,)), ((x,), (z,))),
        (((a,), (), (p,)), ((x,), (), (q,))),
    ]
    legacy = optical()
    lines = [
        SimpleNamespace(id=str(i), component=str(i), source=s, target=t)
        for i, (s, t) in enumerate(raw)
    ]

    class ToyReader:
        def predict(self, png, mode):
            words = []
            for slot, lo, hi, word in decode(png):
                words.append(
                    dict(
                        word=slot,
                        start=lo,
                        end=hi,
                        form_sha256=form_key(word),
                        status="ok",
                        predicted=dict(
                            lemma_id=a if word in ((a,), (c,)) else word[0],
                            upos="N",
                            grammatical_gloss="SG",
                        ),
                    )
                )
            return dict(words=words)

    reader = ToyReader()
    indices = {key: i for i, key in enumerate(keys)}

    def native(seq):
        return tuple(tuple(indices[k] for k in w) for w in seq)

    rows = [
        legacy.Row(
            l.id,
            l.component,
            native(l.source),
            native(l.target),
            legacy.flatten(native(l.source)),
        )
        for l in lines
    ]
    nearest = legacy.EgyptianWriter(
        rows, keys, dict(enumerate(blobs)), legacy.Retrieval.fit(rows), []
    )
    shared, streams, empty_id = project(lines, palette, reader, legacy.render, [])
    arms = {
        mode: fit_arm(stream, shared["targets"], len(shared["target_words"]), empty_id)[
            0
        ]
        for mode, stream in streams.items()
    }
    return PhraseWriter(shared, arms, reader, nearest), lines, palette, keys


def test_em_matches_scalar_oracle():
    src = [(1, 0, 1), (1, 2), (2, 0)]
    tgt = [(0, 2), (1, 2, 1), (0, 1)]
    anchors, info = align(src, tgt, 3)

    def directed(reverse):
        table = defaultdict(lambda: 1.0)
        for _ in range(4):
            mass = defaultdict(float)
            totals = defaultdict(float)
            for a, b in zip(src, tgt):
                cond, emitted = (b, a) if reverse else (a, b)
                for j, w in enumerate(emitted):
                    weights = [
                        table[k, w]
                        * math.exp(
                            -3 * abs((i + 0.5) / len(cond) - (j + 0.5) / len(emitted))
                        )
                        for i, k in enumerate(cond)
                    ]
                    for k, p in zip(cond, weights):
                        mass[k, w] += p / sum(weights)
                        totals[k] += p / sum(weights)
            table = {pair: m / totals[pair[0]] for pair, m in mass.items()}
        return table

    f, r = directed(False), directed(True)
    expected = []
    for a, b in zip(src, tgt):
        expected.append(
            [
                max(
                    range(len(a)),
                    key=lambda i: f[a[i], w]
                    * r[w, a[i]]
                    * math.exp(-3 * abs((i + 0.5) / len(a) - (j + 0.5) / len(b))),
                )
                for j, w in enumerate(b)
            ]
        )
    assert anchors == expected
    assert info["position_pairs"] == 16


def test_occurrences_preserve_crossings_blanks_and_nulls():
    found = list(intervals(4, (9, 0, 8, 7), [2, 2, 0, 2], 0))
    assert (1, 2, 0, 0, "deletion") in found and (3, 4, 4, 4, "deletion") in found
    assert (2, 3, 0, 4, "consistent") not in found
    assert (0, 3, 0, 4, "consistent") in found
    assert (2, 3, 1, 2, "lexical") not in found
    addresses = [x[:4] for x in found]
    assert len(addresses) == len(set(addresses))


def test_context_pools_witnesses_preserves_native_gaps_and_edges():
    rt, lines, palette, keys = fixture()
    png = optical().render(lines[2].source, palette)
    ctx = rt.lattice(png, "context")
    assert [(w["word"], w["start"], w["end"]) for w in ctx["words"]] == [
        (0, 0, 1),
        (2, 3, 4),
    ]
    assert ctx["complete"]
    for mode in ("context", "ink", "nearest"):
        result = rt.predict(png, mode)
        assert result["stop"] == "eos"
        assert optical().read_words(result["png"]) == result["sequence"]
        assert (
            result["length"]
            == sum(map(len, result["sequence"])) + len(result["sequence"]) - 1
        )
        if mode != "nearest":
            seq = []
            for e in result["trace"]["segments"]:
                witness = e["witness"]
                row = lines[int(witness["id"])]
                lo, hi = witness["target"]
                assert rt.expand(e["target_ids"]) == row.target[lo:hi]
                assert e["out_start"] == len(seq)
                seq.extend(row.target[lo:hi])
                assert e["out_end"] == len(seq)
            assert tuple(seq) == result["sequence"]
    candidate = optical().render(((keys[2],), (keys[6],)), palette)
    assert (
        rt.lattice(candidate, "context")["edges"][0]
        != rt.lattice(candidate, "ink")["edges"][0]
    )
    assert rt.predict(candidate, "context")["sequence"] == lines[2].target


def test_coverage_fallback_and_all_deleted():
    rt, lines, palette, keys = fixture()
    unknown = optical().render(((keys[-1],),), palette)
    output = rt.predict(unknown, "ink")
    assert output["status"] == "fallback_nearest"
    assert output["trace"]["dead_ends"] == [0]
    assert output["png"] == rt.predict(unknown, "nearest")["png"]
    assert rt.predict(optical().render((), {}), "context")["status"] == "empty_source"
    # Put a sole witnessed deletion on one singleton in this controlled graph.
    arm = rt.arms["ink"]
    singleton = next(iter(arm.ids.values()))
    arm.edges[(singleton,)] = (1, [[[], 1, [0, 0, 1, 0, 0, "deletion"]]])
    null = rt.predict(optical().render(((keys[0],),), palette), "ink")
    assert (null["status"], null["stop"], null["length"]) == ("all_deleted", "empty", 0)
    assert null["trace"]["segments"][0]["out_end"] == 0
    assert null["png"] == optical().render((), {})


def test_beam_tie_and_terminal_transition():
    rt, _, _, _ = fixture()
    rt.language = SimpleNamespace(
        transition=lambda prev, w: 0.25 if w == -1 and prev == 1 else 0.0
    )

    def edge(end, ids):
        return dict(end=end, target_ids=ids, logprob=0.0)

    graph = dict(
        edges=[[edge(1, [0]), edge(1, [1]), edge(1, [1])]], can_finish=[True, True]
    )
    ids, score, path = rt.best(graph)
    assert ids == (1,) and np.isclose(score, -0.4)
    assert path[0] is graph["edges"][0][1]
