import numpy as np

from ilm.seal_radical_choice import CandidateScorer, assignment
from ilm.seal_radical_writer import Writer


def test_colliding_literals_repeated_slots_and_missing_candidates():
    rows = [dict(id=i, radical=r, gloss=g) for i, (r, g) in enumerate([
        ("木", "木火也"), ("火", "火火也"), ("水", "火火也"), ("水", "水也"), ("火", "熱也"),
    ])]
    fitted, sparse = Writer(rows), CandidateScorer(rows)
    q = np.array([.2, .3, .5])
    expected = fitted.distribution(q)
    assert all(abs(sparse.mass(q, g) - expected[i]) < 1e-14 for i, g in enumerate(fitted.surfaces))
    assert sparse.mass(q, "未見也") == 0
    assert assignment([[.8, .2], [.3, .7]])["decision"] == 1
    assert assignment([[0, 1], [0, .5]])["decision"] == 0


def test_prior_assignment_with_unsupported_publisher_opening():
    from collections import Counter
    from scripts.score_seal_radical_choices import score_pair
    scorer = CandidateScorer([dict(radical="木", gloss="木也")])
    a = dict(split="dev", id="a", source="x", gold=dict(gloss="木也", radical="木", head="甲"),
             q=[1], direct=Counter(), arms=dict(nearest=dict(gloss="木也")), supported=True)
    b = a | dict(id="b", gold=dict(gloss="火也", radical="火", head="乙"), supported=False)
    result = score_pair(a, b, "all", scorer, {"木也": 1.})
    assert result["arms"]["prior"]["matrix"] == [[1., 0.], [1., 0.]]
    assert all(value["decision"] == 0 for value in result["arms"].values())
