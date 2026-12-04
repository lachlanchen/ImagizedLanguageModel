import json
import pytest

from scripts.etym import tla_word_reading_data as data
from scripts.etym.prepare_tla_word_reading import dictionary_record


def test_nonempty_rank_preserves_original_repeated_slot_and_native_crop():
    ink = bytes(range(256)) * 4
    key = data.H(ink)
    seq = ((), (key,), (), (key,), ())
    png = data.pack(seq, {key: ink})
    form = data.H(json.dumps([key], separators=(",", ":")).encode())
    spans = [
        dict(
            id=f"line/word/{slot}",
            position=i,
            word=slot,
            start=start,
            end=start + 1,
            form_sha256=form,
        )
        for i, (slot, start) in enumerate(((1, 1), (3, 4)))
    ]
    row = dict(
        id="line",
        component="a",
        words=spans,
        png_sha256=data.H(png),
        source_sha256="unused",
    )
    line = data._line(row, seq, png, None, {})
    assert [w.png for w in line.words] == [data.pack(((key,),), {key: ink})] * 2
    assert all(type(w) is data.Focal for w in line.words)
    labels = [
        dict(id=w.id, **dict.fromkeys(data.LABELS, str(w.position))) for w in line.words
    ]
    joined = data._line(row, seq, png, labels, {})
    assert [w.lemma_id for w in joined.words] == ["0", "1"]
    with pytest.raises(ValueError, match="Annotation address"):
        data._line(row, seq, png, labels[::-1], {})


def test_unsealed_or_incomplete_output_cannot_open_labels(tmp_path, monkeypatch):
    receipt = tmp_path / "preparation.json"
    receipt.write_bytes(b"fixture")
    monkeypatch.setattr(data, "RECEIPT", receipt)
    monkeypatch.setattr(data, "_receipt", lambda: {"reservation_sha256": "roster"})
    monkeypatch.setattr(
        data,
        "checked",
        lambda *a, **k: pytest.fail("private data opened before validation"),
    )
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps({"bindings": {}, "files": {}}))
    with pytest.raises(ValueError, match="external"):
        list(data.references(freeze_path=p, freeze_sha256="wrong"))
    with pytest.raises(ValueError, match="Unbound"):
        list(data.references(freeze_path=p, freeze_sha256=data.file_hash(p)))
    (tmp_path / "emissions.jsonl.gz").write_bytes(b"changed")
    p.write_text(
        json.dumps(
            {
                "bindings": {"data": data.file_hash(receipt), "split": "roster"},
                "files": {"emissions.jsonl.gz": "expected"},
            }
        )
    )
    with pytest.raises(ValueError, match="Incomplete"):
        list(data.references(freeze_path=p, freeze_sha256=data.file_hash(p)))


def test_dictionary_keeps_edition_and_grammar_evidence():
    lexical = dict(senses=["stehen; aufstehen"], lexical_wording=[True], row=4)
    r = dict(lemma_id="a", chosen="old", qualified=["old"], entries={"old": [lexical]})
    actual = dictionary_record(r)
    assert actual["status"] == "ambiguous" and actual["wording"] == lexical["senses"]
    assert actual["entries"]["old"][0]["row"] == 4
    other = dict(
        lexical,
        senses=["[Suffixpronomen]"],
        lexical_wording=[False],
        sense_status=["lexical"],
    )
    r.update(chosen=None, qualified=[], entries={"old": [other]})
    assert dictionary_record(r)["status"] == "grammar"
    assert data.lookup("absent", {})["status"] == "missing"
