from fractions import Fraction as F

import numpy as np
import pytest

from scripts.audit_seal_radical_support import ConditionalCounts, decision


def test_conditional_integer_pool_and_new_surface():
    fit = [
        {"id": "a", "radical": "木", "gloss": "木也"},
        {"id": "b", "radical": "水", "gloss": "木也"},
        {"id": "c", "radical": "木", "gloss": "木木也"},
        {"id": "d", "radical": "水", "gloss": "明也"},
    ]
    bank = ConditionalCounts(fit)
    # Each of the four templates has prior 1/4. Under 木, two distinct routes
    # paint 木也; under 水, neither observed 水 opening repeats its radical.
    expected = {
        "木": {"木也": F(5, 10), "木木也": F(3, 10), "明也": F(2, 10)},
        "水": {
            "水也": F(2, 10),
            "木也": F(3, 10),
            "水水也": F(2, 10),
            "明也": F(3, 10),
        },
    }
    for r, dist in expected.items():
        col = bank.mixture[:, bank.index[r]].toarray().ravel()
        for i, text in enumerate(bank.texts):
            assert col[i] == pytest.approx(float(dist.get(text, 0)))
        assert col.sum() == pytest.approx(1)
    assert bank.oracle["水"] == ("明也", 0.3)
    assert bank.novel_fraction[bank.index["水"]] == pytest.approx(0.4)
    q = np.array([float({"木": F(1, 4), "水": F(3, 4)}[r]) for r in bank.radicals])
    assert (bank.mixture @ q)[bank.address["水水也"]] == pytest.approx(0.15)
    assert decision("木也", 0.5, "無也", 0)["bits"] is None
