from hashlib import sha256

import pytest

from scripts.etym import fresh_translation_sources as data
from scripts.etym import prepare_fresh_translation_sources as prep


def test_source_priority_length_strata_and_shortfall():
    reps = [dict(component=i, z=i, tier=1, length=i) for i in range(1, 10)]
    weak = dict(component=999, z=999, tier=3, length=1)
    first = prep.pick([weak, *reps], 4)
    assert [r["quartile"] for r in first] == [1, 2, 3, 4]
    assert all(r["tier"] == 1 for r in first)
    assert first == prep.pick([*reversed(reps), weak], 4)
    assert prep.pick([weak, *reps], 20)[-1]["component"] == 999


def test_before_loading_references_require_authentic_freeze_and_cohort(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "preparation.json"
    manifest.write_text("{}")
    freeze = tmp_path / "freeze.json"
    freeze.write_text('{"other":"unrelated"}')
    monkeypatch.setattr(data, "RECEIPT", manifest)
    monkeypatch.setattr(
        data,
        "receipt",
        lambda: dict(files={"sources.zip": "zip", "sources.jsonl": "roster"}),
    )
    with pytest.raises(ValueError, match="output freeze digest"):
        next(data.references(freeze_path=freeze, freeze_sha256="invalid"))
    with pytest.raises(ValueError, match="does not bind"):
        next(
            data.references(
                freeze_path=freeze,
                freeze_sha256=sha256(freeze.read_bytes()).hexdigest(),
            )
        )


def test_base_family_includes_shared_non_endpoint_and_handles_cycles():
    parents = {1: 100, 2: 101, 101: 100, 9: 8, 8: 9}
    seen = {}
    assert prep.ancestor(1, parents, seen) == prep.ancestor(2, parents, seen) == 100
    assert prep.ancestor(9, parents, seen) == prep.ancestor(8, parents, seen) == 8
