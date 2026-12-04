from types import SimpleNamespace

import numpy as np
import pytest

from ilm.visual_lm.translation_memory import Continuations, TranslationMemory, hybrid
from scripts.prepare_visual_translation_memory import collect


def test_position_votes_and_fallback():
    c = Continuations([tuple("ABA"), tuple("BC")], [0.6, 0.4])
    assert c.after(())[1] == {"A": 0.6, "B": 0.4}
    assert c.after(["A"]) == (1, {"B": 0.3, None: 0.3})
    assert c.after(["X", "B", "A"]) == (2, {None: 0.6})
    assert c.after(["X"]) == (0, {})


def test_stable_first_fit_neighbour_and_full_optical_lexical_tie():
    a, b, c = ["%064x" % n for n in range(3)]
    rows = [
        SimpleNamespace(id=str(i), zh=x, en=y)
        for i, (x, y) in enumerate([((a,), (b,)), ((b,), (b,)), ((a, c), (c,))])
    ]
    vector = np.zeros(1024, dtype=np.float32)
    vector[22] = 1
    data, matrix = collect(rows, lambda _: vector)
    bank = TranslationMemory(data, matrix)
    assert bank.neighbours(vector)[:2] == ([0, 1], [0.5, 0.5])
    assert bank.target_ids == ["0", "2"]
    assert bank.lexical((a, c))[:2] == ("2", 1)
    assert bank.lexical(("unseen",))[:2] == ("0", 0)


def test_hybrid_keeps_stop_and_uses_student_label_order_for_ties():
    rt = SimpleNamespace(
        labels=(None, "A", "B"), next_logits=lambda state, prefix: np.zeros(3)
    )
    bank = SimpleNamespace(
        neighbours=lambda vector: ([0, 1], [0.5, 0.5], [1.0, 1.0]),
        targets=[("B",), ("A",)],
        target_ids=["first", "second"],
    )
    seq, stop, trace = hybrid(rt, SimpleNamespace(vector=None), bank)
    assert seq == ("A",) and stop == "eos"
    assert trace["suffix_lengths"] == [0, 1]
    assert hybrid(rt, SimpleNamespace(vector=None), bank, cap=0)[1] == "cap"
    with pytest.raises(ValueError):
        Continuations([("A",)], [0.5])
