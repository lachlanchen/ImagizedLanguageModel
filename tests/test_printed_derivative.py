from collections import defaultdict
from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from io import BytesIO

from ilm import derivative_ink as ink
from ilm.printed_derivative import Reader, prefix_beam, spelling_of_path
from scripts.define_from_scan import analyze


def test_repeats_and_blank_against_enumeration():
    weights = np.array([[1, 2, 4], [3, 4, 2], [5, 4, 1], [2, 6, 7]], dtype=float)
    masses = defaultdict(int)
    for path in product(range(3), repeat=4):
        masses[spelling_of_path(path)] += np.prod([w[i] for w, i in zip(weights, path)])
    assert set(prefix_beam(weights, width=64)) == set(masses)
    result = prefix_beam(weights, width=64)
    assert [masses[s] for s in result] == sorted(masses.values(), reverse=True)


def test_alias_mass_can_change_the_selected_pair():
    reader = Reader(None, None)
    groups = {"a": ("stem", "-a"), "b": ("stem", "-a"), "c": ("base", "c-")}
    def parse(s, arm):
        base, affix = groups.get(s, (None, None))
        return dict(head=s, base=base, affix=affix, arm=arm, status="ok" if base else "abstain")
    reader.parse = parse
    weights = np.array([[1, 3, 3, 5]], dtype=float)
    outputs, cert = reader.decisions(weights, "c")
    assert outputs["greedy"]["head"] == outputs["beam"]["head"] == "c"
    assert outputs["pooled"]["head"] == "a" and outputs["pooled"]["base"] == "stem"
    assert cert["pair_choice"]["certified"] and cert["residual"] == "0"


def test_greedy_can_miss_the_maximum_collapsed_spelling():
    reader = Reader(None, None)
    reader.parse = lambda s, arm: dict(head=s, status="abstain", base=None, affix=None)
    w = np.array([[4,3],[4,3]], dtype=float)
    arms, cert = reader.decisions(w, "")
    assert arms["beam"]["head"] == "a" and cert["head_choice"]["certified"]


def test_analysis_only_reads_no_definition(monkeypatch):
    import scripts.define_from_scan as cli
    monkeypatch.setattr(cli, "publish", lambda *args: pytest.fail("unexpected definition access"))
    reader = Mock()
    reader.predict.return_value = dict(head="educator", base="educate", affix="-or", status="ok")
    files, trace = analyze(reader, b"scan bytes", "beam", analysis_only=True)
    assert trace["mode"] == "beam" and ink.read_answer(files["base.png"]) == "educate"
    assert "page.png" not in files


def test_blank_refused_before_neural_inference():
    im = BytesIO()
    Image.new("L", (25,8), 255).save(im, "PNG")
    with pytest.raises(ValueError, match="no readable ink"):
        Reader(None, None).frames(im.getvalue())


def test_half_mass_shortcut_never_changes_pooled_record():
    reader = Reader(None, None)
    reader.parse = lambda s, arm: dict(head=s, arm=arm, base=None, affix=None, status="abstain", witness={"head": s})
    for row, certain in (([1, 3], True), ([2, 2], False), ([2, 1, 2], False)):
        w = np.array([row], dtype=float)
        g = spelling_of_path(w.argmax(-1).tolist())
        original, _ = reader.select(w, g, "pooled")
        fast, early = reader.select(w, g, "pooled", early=True)
        assert original == fast and early is certain
