"""Fixtures for exact text, release conventions and train/evaluation separation."""

import pytest

from scripts.etym import prepare_decontext as data


@pytest.mark.parametrize(
    ("left", "right", "mode"),
    [
        (3, 5, "byte_exclusive"),
        (3, 4, "byte_inclusive"),
        (2, 4, "char_exclusive"),
        (2, 3, "char_inclusive"),
    ],
)
def test_unicode_offsets(left, right, mode):
    assert data.source_span("é AB!", "AB", left, right) == ((2, 4), mode)


def test_repeated_sentence_needs_a_matching_offset():
    assert data.source_span("one one", "one", 4, 7) == ((4, 7), "byte_exclusive")
    assert data.source_span("one one", "one", 8, 11) == (None, "unresolved")


def test_keep_alternatives_and_identity_in_annotation_order():
    def vote(category, text=""):
        return dict(
            category=category,
            original_sentence="It is busy.",
            decontextualized_sentence=text,
        )

    a = vote("DONE", "The port is busy.")
    b = vote("DONE", "The seaport is busy.")
    assert data.target_strings([a, vote("UNNECESSARY"), b, a, vote("IMPOSSIBLE")]) == [
        "The port is busy.",
        "It is busy.",
        "The seaport is busy.",
    ]
    assert data.target_strings([vote("IMPOSSIBLE")]) == []
    with pytest.raises(ValueError):
        data.target_strings([vote("DONE", " ")])


def test_source_only_access_even_if_references_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "WORK", tmp_path)
    monkeypatch.setattr(data, "PUBLIC", tmp_path)
    path = tmp_path / "dev.sources.jsonl.gz"
    data.write_lines(path, [dict(id="fixture", sentence="Kept spelling .")])
    data.save(
        tmp_path / "preparation.json", dict(files_sha256={path.name: data.sha(path)})
    )
    assert list(data.inputs("dev")) == [dict(id="fixture", sentence="Kept spelling .")]
    with pytest.raises(ValueError, match="after output freeze"):
        list(data.samples("dev"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed bank"):
        list(data.inputs("dev"))
