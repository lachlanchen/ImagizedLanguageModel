import pytest

from scripts.etym import prepare_visual_translation_partition as prep
from scripts.etym import visual_translation_partition as data


def row(rid, domain, component, zh, en):
    return dict(id=rid, domain=domain, component=component, zh_ink=zh, en_ink=en)


def test_transitive_closure_and_cross_domain_quota():
    rows = [
        row("d", "tatoeba", "f", "z1", "e1"),
        row("c", "tatoeba", "f", "z2", "e2"),
        row("b", "kaikki", "g", "z3", "e2"),
        row("a", "kaikki", "h", "z3", "e3"),
        row("e", "kaikki", "f", "z4", "e4"),
    ]
    groups, chosen = prep.select(rows, quota=1)
    assert [r["id"] for r in groups["a"]] == ["d", "c", "b", "a"]
    assert chosen["a"][0] == "tatoeba" and chosen["a"][1] in {"z1", "z2"}
    assert chosen["e"] == ("kaikki", "z4")
    assert prep.select(rows[::-1], quota=1)[1] == chosen


def test_references_require_external_freeze_digest_before_loading(tmp_path):
    path = tmp_path / "freeze"
    path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="freeze SHA"):
        next(data.references(freeze_path=path, freeze_sha256="wrong"))
