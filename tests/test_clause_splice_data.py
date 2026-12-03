"""Synthetic release rows exercise exact ink, release order and split isolation."""

import gzip
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from scripts.etym import prepare_clause_splice as data


@pytest.fixture
def release(tmp_path, monkeypatch):
    private = tmp_path / "private"
    official = tmp_path / "official"
    public = tmp_path / "locators"
    for path in (private, official, public):
        path.mkdir()
    for key, path in (("DATA", private), ("WIKI", official), ("PUBLIC", public)):
        monkeypatch.setattr(data, key, path)

    def render(form):
        if "!" in form:
            raise data.Unrenderable()
        # Two different spellings have identical native ink.
        return sha256(form.replace("alias", "same").encode()).digest() * 32

    data.word_digest.cache_clear()
    monkeypatch.setattr(data, "render", render)
    yield private, official, public
    data.word_digest.cache_clear()


def write_rows(split, sources, official, private):
    rows = b"".join(s.encode() + b"\r\n" for s in sources)
    if split == "train":
        with ZipFile(official / "train.tsv.zip", "w") as z:
            z.writestr("train.tsv", rows)
    else:
        (private / "test.tsv").write_bytes(rows)


def test_first_eligible_native_sources_and_exclusions(release):
    private, official, _ = release
    source = "The same bird ."
    end = "\tFirst . <::::> Bird flies ."
    write_rows(
        "train",
        [
            "bad",
            source + "\tfirst\tonly",
            source + "\tno delimiter",
            "two words" + end,
            source + "\t <::::> Two .",
            source + "\tOne . <::::> !",
            "The band left ." + end,
            source + end,
            "The alias bird ." + end,
            "the same bird ." + end,
            "Unused later sentence ." + end,
        ],
        official,
        private,
    )
    band = data.text_ink("The band left .")
    from collections import Counter

    counts, overlaps = Counter(), Counter()
    admitted = list(data.scan("train", 2, {"band": {band}}, counts, overlaps))
    assert [(r["row"], s, t) for r, s, t in admitted] == [
        (8, source, ("First .", "Bird flies .")),
        (10, "the same bird .", ("First .", "Bird flies .")),
    ]
    assert counts == dict(
        examined=10,
        malformed=2,
        target_count=1,
        source_length=1,
        target_length=1,
        unrenderable=1,
        excluded_prior=1,
        admitted=2,
        duplicate_admitted_source=1,
    )
    assert overlaps == {"band": 1}


def test_independent_originals_and_source_only_reader(release, monkeypatch):
    from collections import Counter

    private, official, public = release
    rows = [
        "The alias bird .\tFirst . <::::> Next .",
        "Other birds fly .\t First .  <::::>  Next .  ",
    ]
    write_rows("test", rows, official, private)
    monkeypatch.setitem(data.LIMIT, "test", 1)
    reasons, overlaps = Counter(), Counter()
    old = {data.text_ink("The same bird .")}
    selected = list(
        data.scan(
            "test", 1, {"current_train": old, "prior_review": old}, reasons, overlaps
        )
    )
    assert reasons["excluded_prior"] == 1
    assert overlaps == {"current_train": 1, "prior_review": 1}
    locpath = public / "test.locators.jsonl.gz"
    with data.packed(locpath) as f:
        for loc, _, _ in selected:
            f.write(data.line(loc))
    data.write_banks(private, "test", selected)
    assert len(data.audit(private, "test", locpath)) == 1
    sid = "wikisplit/test/2"
    expected = tuple(map(data.render, "Other birds fly .".split()))
    first, second = list(data.samples("test"))[0][2]
    assert first == tuple(map(data.render, ["First", "."]))
    assert second == tuple(map(data.render, ["Next", "."]))
    (private / "test.targets.zip").unlink()
    assert list(data.inputs("test")) == [(sid, expected)]
    (private / "test.sources.zip").unlink()
    assert list(data.originals("test")) == [
        (sid, "Other birds fly .", ("First .", "Next ."))
    ]
    text = (private / "test.tsv").read_bytes()
    (private / "test.tsv").write_bytes(text.replace(b"Other", b"Alter"))
    with pytest.raises(ValueError, match="original row"):
        list(data.originals("test"))
    with gzip.open(locpath) as f:
        loc = json.loads(f.readline())
    loc.update(row=1, id="wikisplit/test/1")
    with data.packed(locpath) as f:
        f.write(data.line(loc))
    with pytest.raises(ValueError, match="offset"):
        list(data.originals("test"))


@pytest.mark.parametrize("reader", [data.inputs, data.samples, data.originals])
def test_invalid_split(reader):
    with pytest.raises(ValueError, match="Unknown split"):
        list(reader("dev"))
