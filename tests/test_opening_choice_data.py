"""Exercise release order, both exclusion keys and the source-only inference boundary."""

from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts.etym import prepare_opening_choice as data


@pytest.fixture
def release(tmp_path, monkeypatch):
    official = tmp_path / "release"
    folder = tmp_path / "banks"
    official.mkdir()
    folder.mkdir()
    monkeypatch.setattr(data.old, "WIKI", official)
    monkeypatch.setattr(data, "DATA", folder)
    monkeypatch.setattr(data, "PUBLIC", folder)

    # Glyph aliases and spelling aliases need separate checks.
    def ink(form):
        if form == "invisible":
            raise data.old.Unrenderable
        return sha256(form.replace("alias", "same").encode()).digest() * 32

    data.old.word_digest.cache_clear()
    monkeypatch.setattr(data.old, "render", ink)
    yield official / "test.tsv", folder
    data.old.word_digest.cache_clear()


def raw(texts):
    return b"".join(
        (s + "\tFirst sentence . <::::> Another sentence .\r\n").encode() for s in texts
    )


def test_release_order_and_both_exclusions(release):
    path, _ = release
    path.write_bytes(
        raw(
            [
                "Prior range ends .",
                "The OLD page .",
                "The alias page .",
                "The invisible page .",
                "A new page .",
                "a NEW page .",
                "The last page .",
                "Never examined row .",
            ]
        )
    )
    names = dict(prior={data.old.text_ink("The same page .")})
    norms = dict(prior={data.normalized("Ｔｈｅ  OLD  page .")})
    rows, d = data.candidates(1, 2, names, norms)
    assert [r["row"] for r in rows] == [5, 7]
    assert d["overlaps"]["prior"] == dict(ink=1, normalized=1)
    assert d["counts"] == dict(
        examined=6,
        prior_overlap=2,
        unrenderable=1,
        admitted=2,
        within_cohort_duplicate=1,
    )
    assert [r["row"] for r in d["excluded"]] == [2, 3, 4, 6]


def test_original_reconstruction_and_only_source_files(release, monkeypatch):
    path, folder = release
    path.write_bytes(raw(["Old sample ends .", "A   new page .", "Another new page ."]))
    monkeypatch.setattr(data, "N", 2)
    rows, _ = data.candidates(1, 2, {}, {})
    locpath = folder / data.LOC
    data.write_locs(locpath, rows)
    hashes = data.prepare_native(folder, locpath)
    for row in rows:
        row["source_png_sha256"] = hashes[row["id"]]
    data.write_locs(locpath, rows)
    data.verify_native(folder, locpath)
    refs = list(data.originals("test"))
    assert refs[0] == (
        "wikisplit/test/2",
        "A   new page .",
        ("First sentence .", "Another sentence ."),
    )
    cases = list(data.samples("test"))
    assert list(data.targets("test")) == [(sid, gold) for sid, _, gold in cases]
    with ZipFile(folder / data.PNGS) as z:
        assert len(z.namelist()) == len(rows)
    path.unlink()
    locpath.unlink()
    (folder / "test.targets.zip").unlink()
    assert list(data.inputs("test")) == [(sid, source) for sid, source, _ in cases]
    assert list(data.source_texts("test")) == [(sid, source) for sid, source, _ in refs]
    path.write_bytes(
        raw(["Old sample ends .", "A different page .", "Another new page ."])
    )
    data.write_locs(locpath, rows)
    with pytest.raises(ValueError, match="row length|original row"):
        list(data.originals("test"))


@pytest.mark.parametrize(
    "reader",
    [data.inputs, data.targets, data.samples, data.originals, data.source_texts],
)
def test_bad_split(reader):
    with pytest.raises(ValueError):
        list(reader("dev"))
