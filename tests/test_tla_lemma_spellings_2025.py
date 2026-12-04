import csv
import json
from io import StringIO
from hashlib import sha256

import pytest

from scripts.etym import tla_lemma_spellings_2025 as data
from scripts.etym import tla_translation_data as native


def test_authenticated_forms_and_ambiguity():
    from collections import defaultdict

    alternatives = defaultdict(set)
    bank = data.palette()
    restored = StringIO(newline="")
    fields = json.loads(data.RECEIPT.read_bytes())["raw_fields"]
    writer = csv.DictWriter(
        restored, fields, quoting=csv.QUOTE_ALL, lineterminator="\r\n"
    )
    writer.writeheader()
    for i, row in enumerate(data.records(), 1):
        source = row["raw"]
        writer.writerow(source)
        assert row["row"] == i
        assert (
            row["lemma_id"] == source["tlaID"]
            and row["wikidata_id"] == source["wikidataID"]
        )
        signs = source["hieroglyphs"]
        assert row["hieroglyphs"] == signs and row["codepoints"] == list(
            map(ord, signs)
        )
        assert row["german"] == (
            source["senses"] if source["sensesLanguage"] == "DE" else None
        )
        strict = bool(signs) and all(0x13000 <= ord(sign) <= 0x1342F for sign in signs)
        assert (row["status"] == "strict") == strict
        if strict:
            keys = tuple(native.chip("source", sign)[0] for sign in signs)
            assert list(keys) == row["keys"]
            assert native.read(native.pack((keys,), bank)) == (keys,)
            addr = sha256(
                json.dumps(keys, separators=(",", ":")).encode("ascii")
            ).hexdigest()
            assert row["form_sha256"] == addr
            alternatives[addr].add(row["lemma_id"])
        else:
            assert row["form_sha256"] is None and row["keys"] is None
    assert (
        sha256(restored.getvalue().encode("utf-8")).hexdigest()
        == data.ORIGINALS[data.CSV]
    )
    assert i == 14800 and len(alternatives) == 8260 and len(bank) == 590
    assert sum(len(ids) > 1 for ids in alternatives.values()) == 493
    assert len(list(data.spellings())) == 8856


def test_reject_modified_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PUBLIC", tmp_path)
    (tmp_path / "records.jsonl.gz").write_bytes(b"damaged ledger")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        next(data.records())
