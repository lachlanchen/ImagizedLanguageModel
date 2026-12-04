from types import SimpleNamespace

import pytest

from scripts.etym import prepare_word_translation_sources as prep
from scripts.etym import word_translation_sources as data


def test_select_retains_all_renderable_alternatives_and_only_old_free_originals():
    texts = {
        1: "我的新家。",
        2: "新的方向。",
        3: "全新東西。",
        4: "無人作證。",
        11: "My new home.",
        12: "Home!",
        13: "Direction.",
        14: "Something new.",
        15: "Other things.",
        16: "No witness.",
    }
    rows = {i: SimpleNamespace(text=t, author="editor") for i, t in texts.items()}
    comps = {1: 1, 11: 1, 12: 1, 2: 2, 13: 2, 3: 3, 14: 3, 15: 3, 4: 4, 16: 4}
    links = [(1, 12), (1, 11), (2, 13), (3, 14), (3, 15), (4, 16)]
    bases = {1: 0, 11: 1, 12: 0, 2: 0, 13: 2, 3: 0, 14: 3, 15: 3, 4: 0, 16: 0}
    factors = {s: {"ink": "present"} for s in texts.values()}
    selected, eligible, _ = prep.select(
        links, rows, bases, factors, factors, comps, {3}
    )
    assert selected == [(1, 1, [11, 12], 1)] and eligible == 1


def test_reference_access_requires_cohort_binding(tmp_path, monkeypatch):
    f = tmp_path / "freeze.json"
    f.write_text("{}")
    p = tmp_path / "preparation.json"
    p.write_text("other")
    monkeypatch.setattr(data, "RECEIPT", p)
    monkeypatch.setattr(
        data,
        "receipt",
        lambda: {"files": {"sources.zip": "zip", "sources.jsonl": "roster"}},
    )
    with pytest.raises(ValueError, match="digest"):
        next(data.references(freeze_path=f, freeze_sha256="wrong"))
    with pytest.raises(ValueError, match="does not bind"):
        next(data.references(freeze_path=f, freeze_sha256=data.H(f)))
