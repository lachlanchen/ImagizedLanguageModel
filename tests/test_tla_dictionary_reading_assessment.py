import json

import pytest

from scripts import assess_tla_dictionary_reading as audit


def test_missing_or_changed_other_split_prevents_reference_join(tmp_path, monkeypatch):
    names = ("dev.emissions.jsonl.gz", "test.emissions.jsonl.gz", "pixels.zip")
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    files = {name: audit.native.file_hash(tmp_path / name) for name in names}
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(dict(bindings={}, files=files)))
    pin = audit.native.file_hash(path)
    monkeypatch.setattr(audit, "NEW", tmp_path)
    monkeypatch.setattr(audit, "GRADE", tmp_path / "unavailable-labels")
    (tmp_path / names[1]).write_bytes(b"different test data")
    with pytest.raises(ValueError, match="File mismatch: test"):
        audit.score(pin, tmp_path / "scores")
    assert not (tmp_path / "scores").exists()


def test_eligible_can_keep_same_guess_and_change_can_remain_wrong():
    def row(gold, original, full):
        return dict(
            gold=gold,
            baseline=original,
            full=full,
            exact=original,
            shuffled="z",
            eligible=True,
        )

    data = [
        row("a", "b", "a"),
        row("b", "b", "a"),
        row("c", "c", "c"),
        row("z", "c", "a"),
    ]
    summary = audit.describe(data)
    assert summary["eligible"] == 4 and summary["changed"]["full"] == 3
    assert summary["full_vs"]["baseline"] == dict(both=1, gains=1, losses=1, neither=1)
