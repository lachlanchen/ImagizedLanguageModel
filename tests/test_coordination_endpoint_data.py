from hashlib import sha256
from io import BytesIO

import pytest

from scripts.etym import prepare_coordination_endpoint as data


def render(word):
    if word == "invisible":
        raise data.old.Unrenderable()
    # Distinct spellings may be optical aliases.
    return sha256(word.replace("alias", "one").encode()).digest() * 32


def key(text):
    return sha256(
        b"".join(sha256(render(word)).digest() for word in text.split())
    ).digest()


def collection():
    sources = [
        ("this was consumed first", ""),
        ("THIS WAS CONSUMED FIRST", ""),
        ("two separate source fields", "another"),
        ("too few", ""),
        ("x" * 49 + " one two three", ""),
        ("two and invisible marks", ""),
        ("old normalized source case", ""),
        ("optical alias two three", ""),
        ("first four words here", ""),
        ("FIRST four words here", ""),
        ("second four words here", ""),
    ]
    header = b"coherent_first_sentence\tcoherent_second_sentence\t\xff\n"
    lines = [f"{s}\t{s2}\t".encode() + b"\xfe\t\xff\r\n" for s, s2 in sources]
    stream = BytesIO(header + b"".join(lines))
    rows, audit = data.select(
        stream,
        1,
        2,
        {"old": {key("optical one two three")}},
        {"old": {data.prior.normalized("OLD NORMALIZED SOURCE CASE")}},
        key,
    )
    return stream, rows, audit


def test_release_order_without_decoding_target_or_label():
    stream, rows, audit = collection()
    assert [loc["row"] for loc, _ in rows] == [9, 11]
    for loc, text in rows:
        stream.seek(loc["offset"])
        assert data.source_fields(stream.read(loc["length"])) == (text, "")
    reasons = {r["row"]: r for r in audit["rejected"]}
    assert reasons[2]["matches"] == {"consumed_discofuse_dev_prefix": ["normalized"]}
    assert reasons[7]["matches"] == {"old": ["normalized"]}
    assert reasons[8]["matches"] == {"old": ["ink"]}
    assert audit["counts"] == dict(
        prior_overlap=3,
        two_sources=1,
        source_length=1,
        source_word_width=1,
        unrenderable_source=1,
        admitted=2,
        within_roster_duplicate=1,
    )
    assert not any(
        "target" in field or "type" in field for loc, _ in rows for field in loc
    )


def test_opaque_tail_and_missing_source_delimiter():
    assert data.source_fields(b"a\t\t\xff") == ("a", "")
    with pytest.raises(ValueError, match="delimiter"):
        data.source_fields(b"a\tbroken\n")


def test_sealed_inputs_are_native_and_standalone(tmp_path, monkeypatch):
    _, rows, _ = collection()
    monkeypatch.setattr(data.old, "render", render)
    monkeypatch.setattr(data, "PUBLIC", tmp_path)
    monkeypatch.setattr(data, "WORK", tmp_path)
    monkeypatch.setattr(data, "N", len(rows))
    data.write_bank(tmp_path, rows)
    with data.packed(tmp_path / data.LOC) as stream:
        for loc, _ in rows:
            stream.write(data.line(loc))
    data.save(
        tmp_path / "preparation.json",
        dict(
            protocol_sha256=data.PROTOCOL_SHA,
            count=len(rows),
            roster_sha256=data.sha(tmp_path / data.LOC),
            bank_sha256=data.sha(tmp_path / data.BANK),
        ),
    )
    assert list(data.inputs()) == [
        (loc, tuple(render(w) for w in t.split())) for loc, t in rows
    ]
    with (tmp_path / data.BANK).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="seal"):
        list(data.inputs())
