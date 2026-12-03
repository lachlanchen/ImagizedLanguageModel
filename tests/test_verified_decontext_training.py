import pytest

from scripts.etym import prepare_verified_decontext as bank


def source():
    return dict(
        id="decontext/train/fixture",
        article_url="fixture",
        title="Ada Vale",
        sections=["City council"],
        paragraph="She spoke. In April.",
        sentence="She spoke.",
        span=[0, 10],
    )


def test_exact_inserted_run_stays_within_one_field(monkeypatch):
    monkeypatch.setattr(bank, "visible", bool)
    row = source()
    assert bank.witnesses(row, "Ada Vale spoke.") == [
        dict(field="title", offset=0, target=[0, 2])
    ]
    assert bank.witnesses(row, "Vale City spoke.") == []
    assert bank.witnesses(row, "Ada Vale, spoke.") == []
    assert bank.witnesses(row, "spoke.") == []
    monkeypatch.setattr(bank, "visible", lambda word: word != "Vale")
    assert bank.witnesses(row, "Ada Vale spoke.") == []


def test_train_join_returns_only_reviewed_variant_and_checks_spelling(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(bank, "PUBLIC", tmp_path)
    row = source()
    chosen = dict(
        category="DONE",
        original_sentence=row["sentence"],
        decontextualized_sentence="Ada Vale spoke.",
    )
    row.update(
        annotations=[dict(chosen, decontextualized_sentence="Other target."), chosen]
    )
    item = dict(
        id=row["id"],
        accepted=True,
        category="DONE",
        annotation_index=1,
        source_sha256=bank.data.sha256(bank.encoded(bank.source(row))).hexdigest(),
        target_sha256=bank.data.h(chosen["decontextualized_sentence"]),
    )
    path = tmp_path / "bank.jsonl"
    path.write_bytes(bank.encoded(item))
    bank.data.save(
        tmp_path / "receipt.json", {"sha256": {path.name: bank.data.sha(path)}}
    )
    monkeypatch.setattr(bank.data, "samples", lambda split: iter([row]))
    (output,) = bank.samples()
    assert output["targets"] == ["Ada Vale spoke."]
    assert output["annotations"] == [chosen]
    with pytest.raises(ValueError, match="training only"):
        list(bank.samples("dev"))
    chosen["decontextualized_sentence"] += "!"
    with pytest.raises(ValueError, match="Target hash"):
        list(bank.samples())
