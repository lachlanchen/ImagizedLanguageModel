from fractions import Fraction
from itertools import product
from types import SimpleNamespace

from ilm.seal_gloss_ink import Ink
from ilm.shuowen_context_reader import Model
from scripts.audit_shuowen_context_fit import EMP, TAIL, sha, physical


def test_uniform_tail_can_break_an_exact_assignment_tie():
    p = [Fraction(1, n) for n in (2, 4, 4, 8)]
    assert p[0]*p[3] == p[1]*p[2]
    masses = [EMP*x + TAIL for x in p]
    gap = masses[0]*masses[3] - masses[1]*masses[2]
    assert gap == EMP * TAIL / 8 and gap > 0


def test_cap_and_physical_tie_against_all_short_bodies():
    palette = {sha(bytes([x])*1024): bytes([x])*1024 for x in (17, 31, 43)}
    k, l, suffix = sorted(palette)
    # First physical key has two FIT readings; its lexical reading sorts after 一.
    ink = Ink({"甲": k, "用": k, "一": l, "也": suffix}, palette)
    counts = dict(lengths=[[1,2], [2,2]], readings={k:["甲","用"],l:["一"]},
                  radicals={"木":[{k:2,l:2},{k:1,l:1},{},{}]}, features={})
    model = Model(counts, ink, SimpleNamespace(radicals=["木"]))
    state = dict(mode="context", q=None, context_keys=[])
    unknown = sha(bytes([61])*1024)
    candidates = []
    for n in range(1,6):
        for keys in product((k,l,unknown), repeat=n):
            candidates.append((model.score(state, keys), n, keys))
    best_bits, n, best_keys = min(candidates)
    result = model.free(state)
    assert n == 1 and tuple(result["body_keys"]) == best_keys == (k,)
    assert result["bits"] == best_bits == model.score(state, [l])
    assert result["gloss"] == min("甲","用") + "也" and result["stop"] == "complete"
    assert [sha(b) for b in physical(result["png"])] == [k, suffix]
    assert model.score_details(state,[unknown]*5)["glyph_bits"] == [8202.]*5
