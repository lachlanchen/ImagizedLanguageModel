import json
from zipfile import ZipFile

import pytest

from scripts.etym import tla_open_form_data as d
from scripts.etym import prepare_tla_open_form as prepare
from scripts.etym.prepare_tla_translation import ledger
from scripts.etym import tla_translation_data as n


def test_coverage_uses_full_spelling_and_preserves_space_offsets():
    bank = {}
    seq = n.encode(" 𓀀  𓀀𓀁 𓀁𓀀𓀂 ", "source", bank)
    words = prepare.spans("line", seq, n.pack(seq, bank), {seq[1]}, set(seq[3]))
    assert [
        (w["word"], w["start"], w["end"], w["oov"], w["unseen_sign_cells"])
        for w in words
    ] == [(1, 1, 2, False, 0), (3, 4, 6, True, 0), (4, 7, 10, True, 1)]
    assert [w["position"] for w in words] == [0, 1, 2]


def test_original_alignment_keeps_every_slot():
    row = {
        "id": "l",
        "row": 1,
        "corpus": "earlier_egyptian",
        "component": "c",
        "words": [{"id": "l/word/1", "word": 1}],
    }
    raw = dict(
        transliteration="jw", lemmatization="123|ꞽw", UPOS="PART", glossing="PTCL"
    )
    result = d.aligned_labels(row, raw)
    assert result["alignment"]["aligned"]
    assert result["labels"][0]["lemma_id"] == "123"
    for change in (
        {"lemmatization": "12||x"},
        {"UPOS": ""},
        {"transliteration": "two words"},
    ):
        failed = d.aligned_labels(row, raw | change)
        assert not failed["alignment"]["aligned"]
        assert (
            failed["labels"][0]["id"] == "l/word/1"
            and failed["labels"][0]["lemma_id"] is None
        )


def test_source_scanner_never_decodes_linguistic_fields(tmp_path, monkeypatch):
    upstream = tmp_path / "test.jsonl"
    line = b'{"hieroglyphs": "\\ud80c\\udc00", "lemma": THIS_IS_NOT_JSON}\n'
    upstream.write_bytes(line * 2)
    monkeypatch.setattr(prepare, "original", lambda name: upstream)
    ((i, text, address),) = prepare.raw_sources("x", n.file_hash(upstream), {1})
    assert (i, text, address["offset"], address["record_sha256"]) == (
        1,
        "𓀀",
        len(line),
        n.H(line),
    )


def test_dev_accessor_rejects_tampered_test_before_reading_original(
    tmp_path, monkeypatch
):
    for name in ("ROOT", "RECEIPT", "RESERVATION", "FIT", "FREEZE", "PUBLIC"):
        target = tmp_path if name in ("ROOT", "PUBLIC") else tmp_path / (name + ".json")
        monkeypatch.setattr(d, name, target)
    bank = {}
    seq = n.encode("𓀀", "source", bank)
    png = n.pack(seq, bank)
    source = n.H(png)
    span = prepare.spans("synthetic", seq, png, {}, set())[0]
    files = {}
    rows = {}
    for split in d.SPLITS:
        addr = {
            "id": split,
            "component": split,
            "png_sha256": source,
            "words": [span],
            "source_sha256": n.H(n.dump(seq)),
        }
        roster = tmp_path / (split + ".sources.jsonl.gz")
        ledger(roster, [addr])
        rows[roster.name] = n.file_hash(roster)
        p = tmp_path / (split + ".emissions.jsonl.gz")
        ledger(
            p,
            [
                {
                    "id": split,
                    "component": split,
                    "source": source,
                    "words": [
                        span | {"arms": {arm: {"status": "fixture"} for arm in d.ARMS}}
                    ],
                }
            ],
        )
        files[p.name] = n.file_hash(p)
    pixels = tmp_path / "pixels.zip"
    with ZipFile(pixels, "w") as out:
        out.writestr(source + ".png", png)
    files[pixels.name] = n.file_hash(pixels)
    d.RECEIPT.write_text(json.dumps({"files": rows}))
    d.RESERVATION.write_text("{}")
    d.FIT.write_text("{}")
    d.FREEZE.write_text(
        json.dumps(
            {
                "bindings": {
                    p.name: n.file_hash(p) for p in (d.RECEIPT, d.RESERVATION, d.FIT)
                },
                "files": files,
            }
        )
    )
    digest = n.file_hash(d.FREEZE)
    d.authenticate(d.FREEZE, digest)
    test_ledger = tmp_path / "test.emissions.jsonl.gz"
    test_ledger.write_bytes(test_ledger.read_bytes() + b"X")
    monkeypatch.setattr(
        d, "original", lambda name: pytest.fail("Opened raw labels before both seals")
    )
    with pytest.raises(ValueError, match="Invalid frozen file test"):
        list(d.references("dev", freeze_path=d.FREEZE, freeze_sha256=digest))
