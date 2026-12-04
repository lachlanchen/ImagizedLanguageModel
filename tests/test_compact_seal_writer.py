from itertools import product

import numpy as np

from ilm.compact_seal_writer import Shortlist, compile_routes, exhaustive_mode
from ilm.seal_radical_writer import Writer


def test_singletons_collisions_ties_and_zero_radical_probability():
    pairs = [("火", "大火也")] * 3 + [("水", "水也")] * 2 + [("木", "木木也"),
             ("木", "木火也"), ("火", "火火也"), ("水", "大木也"), ("木", "者也")]
    rows = [dict(id=i, radical=r, gloss=g) for i,(r,g) in enumerate(pairs)]
    full = Writer(rows)
    index = compile_routes(rows)
    limited = Shortlist(rows, index)
    assert len(limited.surfaces) < len(full.surfaces)
    for weights in product(range(4), repeat=3):
        if sum(weights):
            q = np.asarray(weights) / sum(weights)
            assert limited.mode(q) == exhaustive_mode(full, q)


def test_all_literal_fit():
    rows = [dict(id=0,radical="水",gloss="東也"), dict(id=1,radical="木",gloss="西也")]
    full = Writer(rows)
    limited = Shortlist(rows, compile_routes(rows))
    assert limited.mode([.5, .5]) == exhaustive_mode(full, [.5, .5])
